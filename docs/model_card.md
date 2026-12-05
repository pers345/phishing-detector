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

Regularisation strength C is chosen on validation PR-AUC. Thresholds are chosen on validation: *review* = highest threshold reaching 95% recall; *high* = lowest threshold reaching 90% precision.

## Results (fill in after the single W10 test run)

| Model | Split | n | Prevalence | PR-AUC | Precision | Recall | FPR | ms / message |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline A | test | | | | | | | |
| Baseline B | test | | | | | | | |
| Baseline B | cross-source holdout | | | | | | | |
| Baseline B | synthetic stress set | | | | | | | |

## Limitations

- Trained on public corpora that may not resemble manufacturing mail.
- Explanations show correlated words and metadata cues, not proof of intent.
- Scores are not calibrated probabilities unless calibration is shown on validation data.
- Attack language changes over time; no ongoing protection is claimed.
