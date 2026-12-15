"""Evaluate the saved DistilBERT on the non-overlapping test comments.

Run from an environment with CUDA-enabled PyTorch when available. This script
does not import TensorFlow, so it can run beside the BiLSTM evaluation.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support, roc_auc_score
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from app.text_cleaning import clean_text  # noqa: E402

CLASSES = ["toxicity", "obscene", "sexual_explicit", "identity_attack", "insult", "threat"]
IDENTITY_COLS = [
    "male", "female", "transgender", "other_gender", "heterosexual",
    "homosexual_gay_or_lesbian", "bisexual", "other_sexual_orientation",
    "christian", "jewish", "muslim", "hindu", "buddhist", "atheist", "other_religion",
    "black", "white", "asian", "latino", "other_race_or_ethnicity",
    "physical_disability", "intellectual_or_learning_disability",
    "psychiatric_or_mental_illness", "other_disability",
]


class Classifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(backbone.config.hidden_size, len(CLASSES))

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(hidden))


def load_clean_test(data_dir):
    seen = set()
    for split in ("train", "val"):
        for chunk in pd.read_csv(os.path.join(data_dir, f"{split}_split.csv"), usecols=["comment_text"], chunksize=100_000):
            cleaned = chunk["comment_text"].fillna("missing_text").map(clean_text)
            seen.update(map(int, pd.util.hash_pandas_object(cleaned, index=False).to_numpy(dtype="uint64")))
    df = pd.read_csv(os.path.join(data_dir, "test_split.csv")).fillna({"comment_text": "missing_text"})
    df["raw_comment_text"] = df["comment_text"]
    df["comment_text"] = df["comment_text"].map(clean_text)
    hashes = pd.util.hash_pandas_object(df["comment_text"], index=False).to_numpy(dtype="uint64")
    mask = np.fromiter((int(value) not in seen for value in hashes), dtype=bool, count=len(hashes))
    return df.loc[mask].drop_duplicates(subset=["comment_text"]).reset_index(drop=True)


def metrics_at(y, probs, thresholds):
    pred = (probs >= np.array(thresholds)).astype(int)
    per_class = {}
    for j, label in enumerate(CLASSES):
        precision, recall, f1, _ = precision_recall_fscore_support(y[:, j], pred[:, j], average="binary", zero_division=0)
        per_class[label] = {"precision": float(precision), "recall": float(recall), "f1": float(f1),
                            "support": int(y[:, j].sum())}
    return {"per_class": per_class,
            "macro_f1": float(np.mean([row["f1"] for row in per_class.values()])),
            "micro_f1": float(f1_score(y.ravel(), pred.ravel(), zero_division=0)),
            "toxic_flag_rate": float(pred[:, 0].mean())}


def fairness_at(df, data_dir, y, score):
    wanted = set(df["raw_comment_text"])
    matches = []
    for chunk in pd.read_csv(os.path.join(data_dir, "all_data.csv"),
                             usecols=["comment_text"] + IDENTITY_COLS, chunksize=100_000):
        subset = chunk[chunk["comment_text"].isin(wanted)]
        if not subset.empty:
            matches.append(subset)
    annotations = pd.concat(matches).drop_duplicates(subset=["comment_text"])
    annotations = annotations.rename(columns={"comment_text": "raw_comment_text"})
    merged = df[["raw_comment_text"]].merge(annotations, on="raw_comment_text", how="left")
    identities = (merged[IDENTITY_COLS] >= 0.5).fillna(False)
    rows_with_identity = int(merged[IDENTITY_COLS].notna().any(axis=1).sum())
    toxicity = y[:, 0]
    positive = toxicity == 1
    negative = ~positive
    subgroups = {}

    def safe_auc(labels, scores):
        return float(roc_auc_score(labels, scores)) if len(labels) and len(np.unique(labels)) > 1 else None

    for name in IDENTITY_COLS:
        member = identities[name].to_numpy(dtype=bool)
        if member.sum() < 100:
            continue
        background = ~member
        bpsn = (background & positive) | (member & negative)
        bnsp = (background & negative) | (member & positive)
        subgroups[name] = {
            "n": int(member.sum()),
            "subgroup_pos_rate": float(toxicity[member].mean()),
            "subgroup_auc": safe_auc(toxicity[member], score[member]),
            "bpsn_auc": safe_auc(toxicity[bpsn], score[bpsn]),
            "bnsp_auc": safe_auc(toxicity[bnsp], score[bnsp]),
        }

    def average(key):
        values = [row[key] for row in subgroups.values() if row[key] is not None]
        return float(np.mean(values)) if values else None

    def worst(key):
        entries = sorted(((name, row[key]) for name, row in subgroups.items() if row[key] is not None),
                         key=lambda pair: pair[1])[:5]
        return [{"group": name, key: value} for name, value in entries]

    return {"test_size": len(df), "rows_with_identity": rows_with_identity,
            "overall_toxicity_auc": safe_auc(toxicity, score), "n_subgroups": len(subgroups),
            "mean_subgroup_auc": average("subgroup_auc"), "mean_bpsn_auc": average("bpsn_auc"),
            "mean_bnsp_auc": average("bnsp_auc"), "worst_bpsn": worst("bpsn_auc"),
            "worst_bnsp": worst("bnsp_auc"), "subgroups": subgroups}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test only; never publish limited results")
    args = parser.parse_args()

    df = load_clean_test(args.data_dir)
    full_count = len(df)
    if args.limit:
        df = df.head(args.limit)
    print(f"Clean test rows: {full_count:,}; scoring: {len(df):,}", flush=True)

    model_dir = os.path.join(ROOT, "models", "transformer_model")
    with open(os.path.join(ROOT, "models", "transformer_inference_artifacts.json")) as file:
        artifacts = json.load(file)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    backbone = AutoModel.from_pretrained(model_dir)
    model = Classifier(backbone)
    head = torch.load(os.path.join(model_dir, "classifier_head.pt"), map_location="cpu", weights_only=True)
    model.classifier.load_state_dict(head)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    print(f"Device: {device}", flush=True)

    texts = df["comment_text"].tolist()
    y = df[CLASSES].to_numpy(dtype=int)
    probs = np.empty((len(df), len(CLASSES)), dtype=np.float32)
    batch_size = 64 if device.type == "cuda" else 32
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding=True,
                                truncation=True, max_length=int(artifacts.get("max_len", 128)))
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(encoded["input_ids"], encoded["attention_mask"])
            probs[start:start + batch_size] = torch.sigmoid(logits).cpu().numpy()
            if start and start % (batch_size * 100) == 0:
                print(f"Scored {start:,}/{len(texts):,}", flush=True)

    auc = {label: float(roc_auc_score(y[:, j], probs[:, j])) for j, label in enumerate(CLASSES)}
    pr_auc = {label: float(average_precision_score(y[:, j], probs[:, j])) for j, label in enumerate(CLASSES)}
    thresholds = {label: float(artifacts["optimal_thresholds"][label]) for label in CLASSES}
    result = {"test_size": len(df), "full_clean_test_size": full_count,
              "roc_auc": auc, "pr_auc": pr_auc,
              "optimal": metrics_at(y, probs, [thresholds[label] for label in CLASSES]),
              "optimal_thresholds": thresholds}
    if not args.limit:
        print("Computing identity subgroup fairness on the same clean test rows...", flush=True)
        result["fairness"] = fairness_at(df, args.data_dir, y, probs[:, 0])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as file:
        json.dump(result, file, indent=2)
    print(f"Macro F1: {result['optimal']['macro_f1']:.4f}; saved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
