# Model card

_Owner: S3 · Draft in W8 · Finalise in W11 with real numbers_

## Intended use

Ranks manufacturing-related emails for **human review**. Outputs a 0–1 risk score, a band (Lower risk / Review / High priority review) and indicative reasons.

**Not intended for:** automatic blocking or deletion, live inboxes, or any decision without a human check.

## Models

| Model | Features | Classifier | File |
| --- | --- | --- | --- |
| Baseline A | TF-IDF (1–2 grams) of subject + body | Logistic regression, balanced class weights | `models/baseline_a.joblib` |
| Baseline B | Baseline A + 21 metadata features | Logistic regression, balanced class weights | `models/baseline_b.joblib` |
| Metadata RF | 21 metadata features only | Random forest, 300 trees | `models/meta_rf.joblib` |

Digits are replaced with 0 before TF-IDF so the model cannot memorise PO or invoice numbers. Regularisation strength C is chosen on validation PR-AUC. Thresholds are chosen on validation: *review* = highest threshold reaching 95% recall; *high* = lowest threshold reaching 90% precision.

## Results (synthetic evaluation corpus, `python scripts/run_experiments.py`)

All data is synthetic (see data card). Test set used once. Source B was held out entirely.

| Model | Split | n | PR-AUC | Precision / recall / FPR at high-priority threshold | ms / message |
| --- | --- | --- | --- | --- | --- |
| A: Text only | test | 180 | 0.97 | 0.96 / 0.94 / 1.5% | 0.06 |
| B: Text + metadata | test | 180 | 0.92 | 0.98 / 0.94 / 0.8% | 0.37 |
| Metadata only (LR) | test | 180 | 0.93 | 0.98 / 0.83 / 0.8% | 0.34 |
| A: Text only | cross-source holdout | 399 | 0.55 | 0.28 / 0.99 / 85% | 0.04 |
| B: Text + metadata | cross-source holdout | 399 | 0.76 | 0.82 / 0.57 / 4.0% | 0.37 |
| Metadata only (LR) | cross-source holdout | 399 | 0.90 | 0.87 / 0.78 / 4.0% | 0.32 |
| B: Text + metadata | manufacturing stress set | 10 | 1.00 | 1.00 / 1.00 / 0% | 0.94 |

At the review threshold chosen for 95% validation recall (0.03 for model B), model B catches 46 of 47 test phishing emails but also flags 56 of 133 legitimate ones (42% FPR). The review band is a wide net; the high-priority band is the practical alert level.

## Limitations

- Trained on public corpora that may not resemble manufacturing mail.
- Explanations show correlated words and metadata cues, not proof of intent.
- Text features learned some supplier names and template phrases (artifact learning), which explains the cross-source drop.
- Scores are not calibrated probabilities unless calibration is shown on validation data.
- Attack language changes over time; no ongoing protection is claimed.
