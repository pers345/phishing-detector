"""Run the full evaluation in one command and write every number and figure used in the report.

    python scripts/run_experiments.py

Steps: ingest -> dedup + split (source_b held out) -> train 4 models with C and
thresholds chosen on validation -> evaluate once on test, the cross-source
holdout and the manufacturing stress set -> ablation table and figures.

Everything runs offline. Outputs go to reports/ (results.json, tables, PNGs).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix,  # noqa: E402
                             precision_recall_curve)

from src.evaluate import metrics_at  # noqa: E402
from src.model import build_pipeline, prepare, save_bundle, top_terms  # noqa: E402
from src.train import C_GRID, pick_thresholds  # noqa: E402

DATA, MODELS, REPORTS = ROOT / "data/processed", ROOT / "models", ROOT / "reports"
MODEL_KINDS = {
    "text": "A: Text only (TF-IDF + LR)",
    "meta_lr": "Metadata only (LR)",
    "hybrid": "B: Text + metadata (LR)",
    "meta_rf": "Metadata only (random forest)",
}
COLORS = {"text": "#2a6fdb", "meta_lr": "#9aa5b1", "hybrid": "#d1495b", "meta_rf": "#edae49"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})


def sh(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def prepare_data():
    sh("scripts/make_demo_data.py")
    sh("-m", "src.ingest", "--input", "data/synthetic/sample_emails.csv", "--output", "data/processed/emails.csv")
    sh("-m", "src.ingest", "--input", "data/synthetic/stress_set.csv", "--output", "data/processed/stress_set.csv")
    sh("-m", "src.split", "--input", "data/processed/emails.csv", "--outdir", "data/processed",
       "--include-synthetic", "--holdout-source", "source_b", "--force")


def train_all(train, val):
    bundles = {}
    for kind in MODEL_KINDS:
        grid = C_GRID if kind != "meta_rf" else [1.0]
        best = None
        t0 = time.perf_counter()
        for C in grid:
            pipe = build_pipeline(kind, C=C).fit(prepare(train), train.label)
            ap = average_precision_score(val.label, pipe.predict_proba(prepare(val))[:, 1])
            if best is None or ap > best[0]:
                best = (ap, C, pipe)
        ap, C, pipe = best
        th = pick_thresholds(val.label.to_numpy(), pipe.predict_proba(prepare(val))[:, 1], 0.95, 0.90)
        bundle = {"pipeline": pipe, "kind": kind, "thresholds": th,
                  "info": {"C": C, "val_pr_auc": round(ap, 4), "train_seconds": round(time.perf_counter() - t0, 2)}}
        save_bundle(MODELS / f"{kind}.joblib", pipe, kind, th, bundle["info"])
        bundles[kind] = bundle
        print(f"{kind:8s} C={C}  val PR-AUC={ap:.3f}  thresholds={th}")
    return bundles


def evaluate_all(bundles, splits):
    rows, scores = [], {}
    for kind, b in bundles.items():
        for name, df in splits.items():
            t0 = time.perf_counter()
            s = b["pipeline"].predict_proba(prepare(df))[:, 1]
            ms = (time.perf_counter() - t0) * 1000 / len(df)
            scores[(kind, name)] = s
            y = df.label.to_numpy()
            m = metrics_at(y, s, b["thresholds"]["review"])
            mh = metrics_at(y, s, b["thresholds"]["high"])
            rows.append({
                "model": MODEL_KINDS[kind], "kind": kind, "split": name, "n": len(df),
                "prevalence": round(y.mean(), 3),
                "pr_auc": round(average_precision_score(y, s), 3) if len(set(y)) == 2 else None,
                "review_threshold": b["thresholds"]["review"],
                "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                "fpr": m["false_positive_rate"], "accuracy": m["accuracy"],
                "tp": m["confusion_matrix"]["tp"], "fp": m["confusion_matrix"]["fp"],
                "fn": m["confusion_matrix"]["fn"], "tn": m["confusion_matrix"]["tn"],
                "high_threshold": b["thresholds"]["high"],
                "precision_high": mh["precision"], "recall_high": mh["recall"], "fpr_high": mh["false_positive_rate"],
                "ms_per_msg": round(ms, 3),
            })
    return pd.DataFrame(rows), scores


def fig_pr(scores, test, holdout):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (name, df, title) in zip(axes, [("test", test, "In-source test set"),
                                             ("holdout", holdout, "Cross-source holdout (source B)")]):
        for kind in ["text", "meta_lr", "hybrid"]:
            p, r, _ = precision_recall_curve(df.label, scores[(kind, name)])
            ap = average_precision_score(df.label, scores[(kind, name)])
            ax.plot(r, p, color=COLORS[kind], lw=2, label=f"{MODEL_KINDS[kind]}  (PR-AUC {ap:.2f})")
        ax.axhline(df.label.mean(), color="grey", ls="--", lw=1)
        ax.text(0.02, df.label.mean() + 0.02, "random guess", color="grey", fontsize=8)
        ax.set(title=title, xlabel="Recall (share of phishing caught)", xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(loc="lower left", fontsize=8, frameon=False)
    axes[0].set_ylabel("Precision (share of alerts that are phishing)")
    fig.tight_layout()
    fig.savefig(REPORTS / "fig_pr_curves.png", dpi=200)
    plt.close(fig)


def fig_ablation(res):
    sub = res[res.kind.isin(["text", "meta_lr", "hybrid"]) & res.split.isin(["test", "holdout"])]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    kinds, splits = ["text", "meta_lr", "hybrid"], ["test", "holdout"]
    w = 0.36
    for j, sp in enumerate(splits):
        vals = [sub[(sub.kind == k) & (sub.split == sp)].pr_auc.iloc[0] for k in kinds]
        bars = ax.bar(np.arange(3) + (j - 0.5) * w, vals, w, color=["#2a6fdb", "#9aa5b1", "#d1495b"],
                      alpha=1 if sp == "test" else 0.45, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(3), [MODEL_KINDS[k] for k in kinds])
    ax.set(ylabel="PR-AUC", ylim=(0, 1.1), title="Ablation: solid = in-source test, faded = cross-source holdout")
    fig.tight_layout()
    fig.savefig(REPORTS / "fig_ablation.png", dpi=200)
    plt.close(fig)


def fig_confusion(res):
    r = res[(res.kind == "hybrid") & (res.split == "test")].iloc[0]
    n_leg, n_phi = r.tn + r.fp, r.tp + r.fn
    fp_h = int(round(r.fpr_high * n_leg))
    tp_h = int(round(r.recall_high * n_phi))
    mats = [(np.array([[r.tn, r.fp], [r.fn, r.tp]]), f"Review band (score >= {r.review_threshold:.2f})"),
            (np.array([[n_leg - fp_h, fp_h], [n_phi - tp_h, tp_h]]), f"High-priority band (score >= {r.high_threshold:.2f})")]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for ax, (cm, title) in zip(axes, mats):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.sum() / 3 else "black")
        ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
        ax.set_yticks([0, 1], ["Legitimate", "Phishing"])
        ax.set(xlabel="Model decision", title=title)
        ax.title.set_fontsize(9)
    axes[0].set_ylabel("True label")
    fig.suptitle(f"Model B on the test set (n = {int(r.n)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(REPORTS / "fig_confusion_hybrid_test.png", dpi=200)
    plt.close(fig)


def fig_threshold(scores, val, bundle):
    s, y = scores[("hybrid", "val")], val.label.to_numpy()
    ts = np.linspace(0.05, 0.95, 91)
    prec, rec, fpr = [], [], []
    for t in ts:
        pred = s >= t
        tp, fp = (pred & (y == 1)).sum(), (pred & (y == 0)).sum()
        prec.append(tp / max(pred.sum(), 1))
        rec.append(tp / max((y == 1).sum(), 1))
        fpr.append(fp / max((y == 0).sum(), 1))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(ts, rec, color="#d1495b", lw=2, label="Recall")
    ax.plot(ts, prec, color="#2a6fdb", lw=2, label="Precision")
    ax.plot(ts, fpr, color="#444", lw=1.5, ls="--", label="False-positive rate")
    for key, lab in [("review", "Review"), ("high", "High priority")]:
        t = bundle["thresholds"][key]
        ax.axvline(t, color="#888", lw=1, ls=":")
        ax.text(t + 0.01, 0.05 if key == "review" else 0.15, f"{lab} {t:.2f}", fontsize=8, color="#555")
    ax.set(xlabel="Score threshold", ylabel="Rate", ylim=(0, 1.03), title="Model B threshold trade-off (validation set)")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.36, 0.5))
    fig.tight_layout()
    fig.savefig(REPORTS / "fig_threshold.png", dpi=200)
    plt.close(fig)


def fig_coefficients(bundle):
    pipe = bundle["pipeline"]
    names = pipe.named_steps["features"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_.ravel()
    meta = [i for i, n in enumerate(names) if n.startswith("meta__")]
    order = sorted(meta, key=lambda i: coef[i])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    labels = [names[i].replace("meta__", "") for i in order]
    ax.barh(labels, coef[order], color=["#2a6fdb" if c < 0 else "#d1495b" for c in coef[order]])
    ax.axvline(0, color="#444", lw=0.8)
    ax.set(xlabel="Coefficient (red raises risk, blue lowers it)", title="Model B: metadata feature weights")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS / "fig_metadata_weights.png", dpi=200)
    plt.close(fig)
    terms = [names[i] for i in np.argsort(coef)[::-1] if names[i].startswith("text__")][:15]
    return [t.replace("text__", "") for t in terms]


def main():
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    prepare_data()
    train, val = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "val.csv")
    test, holdout = pd.read_csv(DATA / "test.csv"), pd.read_csv(DATA / "holdout_source.csv")
    stress = pd.read_csv(DATA / "stress_set.csv")
    stress_raw = pd.read_csv(ROOT / "data/synthetic/stress_set.csv")
    print(f"train {len(train)}, val {len(val)}, test {len(test)}, holdout {len(holdout)}, stress {len(stress)}")

    bundles = train_all(train, val)
    splits = {"val": val, "test": test, "holdout": holdout, "stress": stress}
    res, scores = evaluate_all(bundles, splits)
    res.to_csv(REPORTS / "results_table.csv", index=False)

    hyb = bundles["hybrid"]
    stress_out = stress_raw[["scenario", "label", "subject"]].copy()
    for kind in ["text", "hybrid"]:
        stress_out[f"score_{kind}"] = np.round(scores[(kind, "stress")], 3)
    stress_out["decision_hybrid"] = [
        "High priority review" if s >= hyb["thresholds"]["high"] else "Review" if s >= hyb["thresholds"]["review"] else "Lower risk"
        for s in scores[("hybrid", "stress")]]
    stress_out.to_csv(REPORTS / "stress_set_predictions.csv", index=False)

    fig_pr(scores, test, holdout)
    fig_ablation(res)
    fig_confusion(res)
    fig_threshold(scores, val, hyb)
    top_text = fig_coefficients(hyb)

    example = stress.iloc[0].to_dict()
    summary = {
        "sizes": {k: int(len(v)) for k, v in {"train": train, "val": val, "test": test, "holdout": holdout, "stress": stress}.items()},
        "prevalence": {k: round(float(v.label.mean()), 3) for k, v in {"train": train, "test": test, "holdout": holdout}.items()},
        "models": {k: {"C": b["info"]["C"], "val_pr_auc": b["info"]["val_pr_auc"], "thresholds": b["thresholds"],
                       "train_seconds": b["info"]["train_seconds"]} for k, b in bundles.items()},
        "top_text_terms_hybrid": top_text,
        "example_explanation": {"subject": example["subject"], "top_terms": top_terms(hyb, example, 6)},
    }
    (REPORTS / "results.json").write_text(json.dumps(summary, indent=2, default=float))
    print(res[res.split != "val"][["kind", "split", "n", "pr_auc", "precision", "recall", "fpr", "precision_high", "recall_high", "fpr_high", "ms_per_msg"]].to_string(index=False))
    print(stress_out.to_string(index=False))


if __name__ == "__main__":
    main()
