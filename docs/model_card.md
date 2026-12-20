# Model card

_Owner: S3 · Draft in W8 · Finalise in W11 with real numbers_

## Intended use

Ranks emails for **human review**. Outputs a 0–1 risk score, a band (Lower risk / Review / High priority review) and indicative reasons.

**Not intended for:** automatic blocking or deletion, live inboxes, or any decision without a human check.

## Models

| Model | Features | Classifier | File |
| --- | --- | --- | --- |
| A: Text only | TF-IDF (1–2 grams) of subject + body | Logistic regression, balanced class weights | `models/text.joblib` |
| B: Text + metadata | Model A + 21 metadata features | Logistic regression, balanced class weights | `models/hybrid.joblib` |
| Metadata only (LR) | 21 metadata features only | Logistic regression | `models/meta_lr.joblib` |
| Metadata RF | 21 metadata features only | Random forest, 300 trees | `models/meta_rf.joblib` |

Digits are replaced with 0 before TF-IDF so the model cannot memorise order, invoice or reference numbers. Regularisation strength C is chosen on validation PR-AUC. Thresholds are chosen on validation: *review* = highest threshold reaching 95% recall; *high* = lowest threshold reaching 90% precision.

## Results (synthetic evaluation corpus, `python scripts/run_experiments.py`)

All data is synthetic (see data card). Test set used once. Source B was held out entirely.

| Model | Split | n | PR-AUC | Precision / recall / FPR at chosen threshold | ms / message |
| --- | --- | --- | --- | --- | --- |
| A: Text only | test | 179 | 0.93 | 0.98 / 0.94 / 0.8% | 0.05 |
| B: Text + metadata | test | 179 | 0.98 | 0.98 / 0.94 / 0.8% | 0.36 |
| Metadata only (LR) | test | 179 | 0.97 | 0.96 / 0.91 / 1.5% | 0.32 |
| A: Text only | cross-source holdout | 399 | 0.77 | 0.93 / 0.14 / 0.3% | 0.04 |
| B: Text + metadata | cross-source holdout | 399 | 0.90 | 0.94 / 0.80 / 1.7% | 0.36 |
| Metadata only (LR) | cross-source holdout | 399 | 0.87 | 0.92 / 0.79 / 2.3% | 0.34 |
| B: Text + metadata | scenario stress set | 10 | 1.00 | 1.00 / 1.00 / 0% | 0.90 |

For models A and B one threshold met both validation targets (95% recall and 90% precision), so the review and high-priority bands coincide (0.60 and 0.59). At that threshold model B caught 44 of 47 test phishing emails with 1 false alarm, but on the unseen source it caught 79 of 99, while model A caught only 14 of 99.

## Limitations

- Trained and tested on synthetic email; real phishing is more varied.
- Explanations show correlated words and metadata cues, not proof of intent.
- Text features learn the wording of the training source, which explains the cross-source drop.
- Scores are not calibrated probabilities unless calibration is shown on validation data.
- Attack language changes over time; no ongoing protection is claimed.
