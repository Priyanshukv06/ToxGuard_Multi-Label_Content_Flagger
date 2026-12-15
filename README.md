---
title: ToxGuard API
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
---

# 🛡️ ToxGuard Multi-Label Content Flagger

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)](https://toxguard-06.streamlit.app/)
[![API Backend](https://img.shields.io/badge/API_Backend-Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://gencoder-toxguard-api.hf.space)
[![GitHub](https://img.shields.io/badge/GitHub-Source_Code-181717?logo=github&style=for-the-badge)](https://github.com/Priyanshukv06/ToxGuard_Multi-Label_Content_Flagger.git)

A portfolio content-moderation demo that detects overall toxicity and five overlapping sublabels using two BiLSTM pipelines and an optional fine-tuned DistilBERT model. Predictions are decision support, not automatic moderation decisions.

---

## 🔗 Live Deployments

* **Frontend Dashboard (Streamlit):** [https://toxguard-06.streamlit.app/](https://toxguard-06.streamlit.app/)
* **Backend API (Hugging Face Spaces):** [https://gencoder-toxguard-api.hf.space](https://gencoder-toxguard-api.hf.space)
* **API Documentation:** [https://gencoder-toxguard-api.hf.space/docs](https://gencoder-toxguard-api.hf.space/docs)

---

## 🚀 Features

- **Multiple Model Backends**:
  - *Multi-Label BiLSTM*: Single-pass prediction for all 6 labels.
  - *Two-Stage BiLSTM*: High-recall toxicity filter followed by a specialist sublabel classifier.
  - *Transformer (DistilBERT)*: Fine-tuned transformer baseline with per-word explainability.
  - *Both (OR Ensemble)*: Runs the two BiLSTM models and flags the content if *either* detects toxicity.
- **Model inspection**: Attention-rollout word highlighting shows where attention flowed. It is not a causal explanation of a prediction.
- **Configurable BiLSTM Thresholds**: 5 presets (Lenient to Aggressive) change the precision/recall trade-off. DistilBERT uses fixed validation-selected thresholds.
- **Batch Processing**: Upload a CSV to analyze up to 1,000 comments in bounded API requests.
- **Detailed Insights**: View raw probabilities, confidence levels, side-by-side model comparisons, real held-out metrics, and per-identity fairness/bias analysis.

## 🧠 Model Architecture

This system compares three model families trained on the same data/splits:

1. **Multi-Label BiLSTM**
   - A standard approach with a shared BiLSTM encoder and 6 independent sigmoid outputs.
2. **Two-Stage BiLSTM**
   - **Stage 1 (Filter)**: A binary classifier trained solely on overall toxicity.
   - **Stage 2 (Specialist)**: A 5-label sublabel classifier takes the raw text *plus* the probability and discrete prediction from Stage 1 as meta-features. Serving runs Stage 2 only for comments above the Stage-1 threshold selected for 95% validation recall.
3. **Transformer (DistilBERT)** — *optional, lazy-loaded*
   - Fine-tuned `distilbert-base-uncased` with a linear classification head on top of the `[CLS]` token.
   - Model inspection via **attention rollout** (Abnar & Zuidema, 2020): attention matrices are averaged across heads and multiplied across all 6 layers (with residual-connection correction), then WordPiece subwords are merged for display. Attention scores do not establish that a word caused the output.
   - Not required for the API to run — if the model isn't present or `torch`/`transformers` aren't installed, `model_choice="transformer"` simply returns a clear error instead of breaking anything else.

## 🛠️ Tech Stack

- **Backend API**: FastAPI, Uvicorn, TensorFlow 2.22 with legacy TF-Keras for saved-model compatibility, PyTorch (CPU-only in deployment)
- **Frontend UI**: Streamlit (with custom dark theme CSS)
- **Data Processing**: Pandas, NumPy
- **Deployment**: Docker, Hugging Face Spaces (16GB RAM Tier), Streamlit Community Cloud

## 📂 Repository Structure

```text
.
├── app/                        # FastAPI Backend
│   ├── main.py                 # API Entrypoint
│   ├── inference.py            # Core ML prediction logic
│   ├── model_loader.py         # Loads TF SavedModels into memory
│   └── routers/                # API Endpoints (/predict, /data)
├── frontend/                   # Streamlit Frontend
│   └── streamlit_app.py        # UI code
├── models/                     # SavedModel + transformer artifacts (see below)
├── scripts/                    # Utilities (evaluate, fairness_eval, train_transformer, sample data)
├── Dockerfile                  # Lean deployment image
└── requirements_backend.txt    # Backend dependencies
```

## 💻 Local Development

### 1. Start the Backend (FastAPI)

```bash
pip install -r requirements_backend.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Start the Frontend (Streamlit)

```bash
cd frontend
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 🌐 API Endpoints

- `POST /api/v1/predict`: Single text analysis. `model_choice` ∈ `multilabel` | `two_stage` | `transformer` | `both`; set `explain: true` with `transformer` to get word-level attention-rollout scores.
- `POST /api/v1/predict/batch`: Bulk analysis for multiple texts (no explanations, to keep latency low).
- `GET /api/v1/data/random`: Get a random comment from the test dataset.

## 📊 Sample Data

The `data_sample/test_sample.json` file holds a stratified draw from the test split
(5,000 non-toxic plus up to 5,000 toxic, sampled to cover each subtype) that powers the
"Randomize Comment" feature. Regenerate it with `python scripts/prepare_sample_data.py`.

## Evaluation and limits

The prepared CSVs are derived from the English [Jigsaw Unintended Bias in
Toxicity Classification dataset](https://huggingface.co/datasets/google/jigsaw_unintended_bias),
released under CC0. The six annotation scores were binarized at 0.5, and
iterative stratification created this project's train, validation, and test
splits. These are project-created splits, not the Kaggle competition split.

The prepared data contains 1,279,689 training rows, 319,923 validation rows, and
399,904 test rows. DistilBERT training sampled 150,000 rows from the training split.
On the original test split, saved optimal-threshold macro F1 was 0.524
(single BiLSTM), 0.523 (two-stage BiLSTM), and 0.539 (DistilBERT).
Balanced-preset results differ.

An audit after applying the same text cleaning as inference found 6,705 test
rows overlapping the train or validation splits, plus 568 remaining duplicate
test rows. This overlap may inflate the original saved test metrics. A clean
test evaluation excludes these rows. On the remaining 392,631 comments,
balanced-preset macro F1 is 0.525 (single BiLSTM) and 0.521 (two-stage BiLSTM).
Validation-selected threshold macro F1 is 0.522 (single BiLSTM), 0.521
(two-stage BiLSTM), and 0.538 (DistilBERT).
The clean BiLSTM fairness evaluation found 178,686 test comments with identity
annotations. Mean BPSN AUC is 0.920 (single BiLSTM) and 0.918 (two-stage);
the lowest BPSN groups include Black, White, and gay/lesbian mentions, showing
false-positive risk for identity language. These subgroup checks are diagnostic,
not proof of fairness. DistilBERT's mean BPSN AUC is 0.939; its lowest groups
include heterosexual, gay/lesbian, and Black mentions. Python preprocessing
strips non-ASCII characters, so
this demo should not be used as a multilingual moderation system.

The public API limits prediction requests to 4,000 characters per text, 50
texts and 20,000 characters per batch, and a 128 KiB request body. It also
applies a global in-process request quota and concurrency limit. These bounds
protect the CPU demo; they do not make it a production moderation service.
The Streamlit server and UI cap CSV uploads at 5 MiB and CSV downloads escape
spreadsheet formula prefixes.

## 📈 Model Metrics

The dashboard's summary metrics are computed from the clean held-out test set.
The illustrative PR curves use a separate stratified sample and are labeled as such:
The commands below need the local prepared CSVs in `data/input` (not committed to
the public repository). Set `TOXGUARD_DATA_DIR` for the BiLSTM scripts if they
live elsewhere, and pass that directory to the transformer script.

```bash
python scripts/evaluate.py                 # -> models/metrics.json (clean BiLSTM metrics)
python scripts/evaluate_transformer_clean.py --data-dir data/input --out .audit/transformer_full.json
python scripts/fairness_eval.py            # -> models/fairness.json (clean BiLSTM subgroup AUC)
python scripts/merge_clean_eval.py --transformer .audit/transformer_full.json
```

## 🤖 Training the Transformer

```bash
python scripts/train_transformer.py   # fine-tunes DistilBERT, saves models/transformer_model/
```

Needs `torch` + `transformers` (already in `requirements_backend.txt`). GPU recommended for
training (CPU works but is slow); serving runs on CPU either way. See
`notebooks/distilbert_transformer.ipynb` for the exploratory version with the training rationale.
