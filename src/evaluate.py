"""Evaluate a saved model on one split and write a metrics report.

Reports precision, recall, F1, false-positive rate, PR-AUC, the confusion
matrix at each threshold, latency per message, and a PR curve figure.
Accuracy is included for context only.

Evaluating on --split test is logged in reports/test_runs.log. The plan
is to do this ONCE, in week 10, after thresholds are fixed.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
)

from src.model import load_bundle, score  # noqa: E402

SPLIT_FILES = {
    "val": "val.csv", "test": "test.csv",
    "holdout": "holdout_source.csv", "synthetic": "synthetic_stress.csv",
}


def metrics_at(y, s, t: float) -> dict:
    pred = (s >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(t), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) else None,
        "accuracy": round(accuracy_score(y, pred), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--split", choices=list(SPLIT_FILES), default="val")
    ap.add_argument("--file", type=Path, default=None, help="evaluate any ingested CSV instead of a named split")
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()

    path = args.file or args.data / SPLIT_FILES[args.split]
    split_name = args.file.stem if args.file else args.split
    df = pd.read_csv(path)
    bundle = load_bundle(args.model)
    y = df["label"].to_numpy()

    start = time.perf_counter()
    s = score(bundle, df)
    ms_per_msg = (time.perf_counter() - start) * 1000 / max(len(df), 1)

    has_both = len(np.unique(y)) == 2
    report = {
        "model": str(args.model), "kind": bundle["kind"], "split": split_name,
        "n": int(len(df)), "phishing_prevalence": round(float(y.mean()), 4),
        "pr_auc": round(average_precision_score(y, s), 4) if has_both else None,
        "latency_ms_per_message": round(ms_per_msg, 3),
        "thresholds": bundle["thresholds"],
        "at_review_threshold": metrics_at(y, s, bundle["thresholds"]["review"]),
        "at_high_threshold": metrics_at(y, s, bundle["thresholds"]["high"]),
        "at_0.5": metrics_at(y, s, 0.5),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }

    args.reports.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model.stem}_{split_name}"
    (args.reports / f"{stem}_metrics.json").write_text(json.dumps(report, indent=2))

    if has_both:
        p, r, _ = precision_recall_curve(y, s)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(r, p, lw=1.5)
        ax.axhline(y.mean(), ls="--", lw=1, color="grey", label=f"prevalence {y.mean():.2f}")
        ax.set(xlabel="Recall (phishing caught)", ylabel="Precision",
               title=f"{bundle['kind']} on {split_name} · PR-AUC {report['pr_auc']:.3f}", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(args.reports / f"{stem}_pr_curve.png", dpi=150)

    if split_name == "test":
        with open(args.reports / "test_runs.log", "a") as log:
            log.write(f"{report['evaluated_at']}\t{args.model}\tPR-AUC={report['pr_auc']}\n")
        print("NOTE: test-set evaluation logged in reports/test_runs.log")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
