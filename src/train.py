"""Train a model on train.csv, tune it on val.csv, pick review thresholds on val.csv.

The test set is never read here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.model import DEFAULT_THRESHOLDS, build_pipeline, prepare, save_bundle

C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]


def pick_thresholds(y_true, scores, target_recall: float, target_precision: float) -> dict:
    """review = highest threshold that still reaches target recall;
    high = lowest threshold that reaches target precision (if any)."""
    precision, recall, thr = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    if len(thr) == 0:
        return dict(DEFAULT_THRESHOLDS)
    ok_recall = np.where(recall >= target_recall)[0]
    review = float(thr[ok_recall[-1]]) if len(ok_recall) else float(thr[0])
    ok_prec = np.where(precision >= target_precision)[0]
    high = float(thr[ok_prec[0]]) if len(ok_prec) else max(review, 0.8)
    return {"review": round(review, 4), "high": round(max(high, review), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["text", "hybrid", "meta_lr", "meta_rf"], required=True)
    ap.add_argument("--data", type=Path, required=True, help="folder with train.csv and val.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--target-precision", type=float, default=0.90)
    args = ap.parse_args()

    train = pd.read_csv(args.data / "train.csv")
    val = pd.read_csv(args.data / "val.csv")
    X_tr, y_tr = prepare(train), train["label"].to_numpy()
    X_va, y_va = prepare(val), val["label"].to_numpy()

    grid = C_GRID if args.model != "meta_rf" else [None]
    results = []
    for C in grid:
        pipe = build_pipeline(args.model, C=C or 1.0).fit(X_tr, y_tr)
        ap_score = average_precision_score(y_va, pipe.predict_proba(X_va)[:, 1])
        results.append((ap_score, C, pipe))
        print(f"C={C}: validation PR-AUC {ap_score:.3f}")
    best_ap, best_C, best = max(results, key=lambda r: r[0])

    thresholds = pick_thresholds(y_va, best.predict_proba(X_va)[:, 1], args.target_recall, args.target_precision)
    info = {
        "C": best_C, "val_pr_auc": round(best_ap, 4),
        "n_train": int(len(train)), "n_val": int(len(val)),
        "target_recall": args.target_recall, "target_precision": args.target_precision,
    }
    save_bundle(args.out, best, args.model, thresholds, info)
    print(json.dumps({"model": args.model, "thresholds": thresholds, **info}, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
