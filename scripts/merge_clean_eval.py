"""Merge separately computed clean DistilBERT metrics and fairness into dashboard JSON."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformer", type=Path, required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    metrics_path = root / "models" / "metrics.json"
    fairness_path = root / "models" / "fairness.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    fairness = json.loads(fairness_path.read_text(encoding="utf-8"))
    transformer = json.loads(args.transformer.read_text(encoding="utf-8"))

    size = transformer["test_size"]
    if size != metrics["test_size"] or size != fairness["test_size"]:
        raise ValueError("The three results must use the same clean test cohort")
    tf_fairness = transformer.get("fairness")
    if not tf_fairness or tf_fairness["test_size"] != size:
        raise ValueError("Transformer fairness is missing or uses a different cohort")
    if tf_fairness["rows_with_identity"] != fairness["rows_with_identity"]:
        raise ValueError("Identity annotation coverage differs between evaluations")

    metrics["transformer"] = {key: value for key, value in transformer.items()
                              if key not in {"test_size", "full_clean_test_size", "fairness"}}
    fairness["transformer"] = {key: value for key, value in tf_fairness.items()
                               if key not in {"test_size", "rows_with_identity"}}
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    fairness_path.write_text(json.dumps(fairness, indent=2) + "\n", encoding="utf-8")
    print(f"Merged clean DistilBERT evaluation for {size:,} test comments")


if __name__ == "__main__":
    main()
