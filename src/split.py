"""Deduplicate, then make stratified train / validation / test splits.

Order matters: duplicates and near-duplicates are removed BEFORE splitting
so the same template cannot appear in both training and test data.
Optionally, one whole source is held out (--holdout-source) for the
cross-source test in RQ3. Synthetic rows always go to their own file.

The test file is written once with a SHA-256 hash in test.sha256 so the
team can prove it was not changed after week 4.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import RANDOM_SEED


def fingerprint(subject: str, body: str) -> str:
    """Near-duplicate key: lowercase, digits and whitespace collapsed."""
    text = f"{subject} {body}".lower()
    text = re.sub(r"\d+", "0", text)
    text = re.sub(r"[^a-z0 ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return hashlib.md5(text.encode()).hexdigest()


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    fp = [fingerprint(s, b) for s, b in zip(df["subject"].fillna(""), df["body"].fillna(""))]
    df = df.assign(_fp=fp)
    conflicting = df.groupby("_fp")["label"].nunique()
    conflicting = set(conflicting[conflicting > 1].index)
    if conflicting:
        print(f"Dropping {df['_fp'].isin(conflicting).sum()} rows whose duplicates carry conflicting labels")
        df = df[~df["_fp"].isin(conflicting)]
    before = len(df)
    df = df.drop_duplicates("_fp").drop(columns="_fp")
    print(f"Removed {before - len(df)} duplicates / near-duplicates")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--val-size", type=float, default=0.15)
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--holdout-source", default=None, help="source name kept out for cross-source testing")
    ap.add_argument("--force", action="store_true", help="overwrite an existing locked test set")
    ap.add_argument("--include-synthetic", action="store_true",
                    help="treat synthetic rows as normal data (pipeline smoke test with the demo corpus only)")
    args = ap.parse_args()

    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "test.csv").exists() and not args.force:
        raise SystemExit("test.csv already exists and is locked. Use --force only with team agreement.")

    df = pd.read_csv(args.input)
    is_syn = df["synthetic"].astype(str).str.lower() == "true"
    if args.include_synthetic:
        print("WARNING: synthetic rows used as training data (smoke test only, not for reported results)")
        synthetic, df = df.iloc[0:0], dedupe(df)
    else:
        synthetic, df = df[is_syn], dedupe(df[~is_syn])

    if args.holdout_source:
        holdout = df[df["source"] == args.holdout_source]
        df = df[df["source"] != args.holdout_source]
        holdout.to_csv(out / "holdout_source.csv", index=False)
        print(f"Cross-source holdout: {len(holdout)} rows from '{args.holdout_source}'")

    train_val, test = train_test_split(df, test_size=args.test_size, stratify=df["label"], random_state=RANDOM_SEED)
    rel_val = args.val_size / (1 - args.test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["label"], random_state=RANDOM_SEED)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:>5}: {len(part):5d} rows, {part['label'].mean():.1%} phishing")
    if len(synthetic):
        synthetic.to_csv(out / "synthetic_stress.csv", index=False)
        print(f"synthetic stress set: {len(synthetic)} rows")

    digest = hashlib.sha256((out / "test.csv").read_bytes()).hexdigest()
    (out / "test.sha256").write_text(digest + "\n")
    print(f"Test set locked, sha256 {digest[:12]}...")


if __name__ == "__main__":
    main()
