"""Model definitions, scoring and explanations shared by training, evaluation and the dashboard."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import RANDOM_SEED
from src.features import MetadataFeatures

INPUT_COLUMNS = [
    "subject", "body", "sender_domain", "reply_to_domain", "urls",
    "n_attachments", "spf", "dkim", "dmarc",
]
DEFAULT_THRESHOLDS = {"review": 0.5, "high": 0.8}


def join_text(X: pd.DataFrame) -> pd.Series:
    """Subject + body as one string (subject repeated to give it extra weight).

    Digits are replaced by 0 so the model cannot memorise specific PO,
    invoice or phone numbers (a shortcut that does not generalise)."""
    text = X["subject"].fillna("") + " " + X["subject"].fillna("") + " " + X["body"].fillna("")
    return text.str.replace(r"\d", "0", regex=True).str.strip()


def _text_name(transformer, input_features):
    return ["text"]


def _text_branch() -> Pipeline:
    return Pipeline([
        ("join", FunctionTransformer(join_text, feature_names_out=_text_name)),
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, max_df=0.95,
                                  sublinear_tf=True, max_features=50_000)),
    ])


def _meta_branch() -> Pipeline:
    return Pipeline([("meta", MetadataFeatures()), ("scale", StandardScaler())])


def build_pipeline(kind: str, C: float = 1.0) -> Pipeline:
    """kind: 'text' (baseline A), 'hybrid' (baseline B), 'meta_lr' (metadata only, for ablation), 'meta_rf' (random forest on metadata)."""
    if kind == "text":
        feats = ColumnTransformer([("text", _text_branch(), INPUT_COLUMNS)])
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=RANDOM_SEED)
    elif kind == "hybrid":
        feats = ColumnTransformer([("text", _text_branch(), INPUT_COLUMNS),
                                   ("meta", _meta_branch(), INPUT_COLUMNS)])
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=RANDOM_SEED)
    elif kind == "meta_lr":
        feats = ColumnTransformer([("meta", _meta_branch(), INPUT_COLUMNS)])
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=RANDOM_SEED)
    elif kind == "meta_rf":
        feats = ColumnTransformer([("meta", MetadataFeatures(), INPUT_COLUMNS)])
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("features", feats), ("clf", clf)])


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure every input column exists with safe defaults."""
    df = df.copy()
    for col in INPUT_COLUMNS:
        if col not in df:
            df[col] = 0 if col == "n_attachments" else ("unknown" if col in ("spf", "dkim", "dmarc") else "")
    text_cols = [c for c in INPUT_COLUMNS if c != "n_attachments"]
    df[text_cols] = df[text_cols].fillna("").astype(str)
    df["n_attachments"] = pd.to_numeric(df["n_attachments"], errors="coerce").fillna(0)
    return df[INPUT_COLUMNS]


def save_bundle(path: Path, pipeline: Pipeline, kind: str, thresholds: dict, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "kind": kind, "thresholds": thresholds, "info": info}, path)


def load_bundle(path: Path) -> dict:
    """Only load model files your own team produced: joblib files can run code when loaded."""
    return joblib.load(path)


def band(score: float, thresholds: dict) -> str:
    if score >= thresholds["high"]:
        return "High priority review"
    if score >= thresholds["review"]:
        return "Review"
    return "Lower risk"


def score(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    return bundle["pipeline"].predict_proba(prepare(df))[:, 1]


def top_terms(bundle: dict, record: dict, k: int = 8) -> list[tuple[str, float]]:
    """Largest positive contributions (coefficient x value) for linear models.

    Indicative only: correlated tokens mean this is not proof of intent.
    """
    pipe = bundle["pipeline"]
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []
    feats = pipe.named_steps["features"]
    x = feats.transform(prepare(pd.DataFrame([record])))
    x = x.toarray().ravel() if hasattr(x, "toarray") else np.asarray(x).ravel()
    names = feats.get_feature_names_out()
    contrib = x * clf.coef_.ravel()
    order = np.argsort(contrib)[::-1]
    out = []
    for i in order[:k]:
        if contrib[i] <= 0:
            break
        out.append((names[i].split("__", 1)[-1], float(contrib[i])))
    return out
