# AI-Based Phishing Email Detection

An offline academic prototype that scores emails for phishing risk and explains *why*, so a person or a security analyst can make the final call. It covers the everyday phishing people and organisations receive: fake bank and account-suspension alerts, parcel-fee scams, tax refunds and prizes, credential-harvesting document shares, invoice and payroll fraud, and boss impersonation.

> **Prototype only.** It never connects to a live inbox, never opens attachments or URLs, and never deletes messages. Scores are review recommendations and can be wrong.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 0. (Optional) regenerate the synthetic demo data
python scripts/make_demo_data.py

# 1. Build the dataset. Until real data is approved, use the synthetic demo corpus:
python -m src.ingest --input data/synthetic/sample_emails.csv --output data/processed/emails.csv
#    Real data: a CSV (label, subject, body, sender, ...) or a folder of .eml files
#    python -m src.ingest --input data/raw/phish_eml --label 1 --source phishcorpus --output data/processed/emails.csv --append

# 2. Make leak-free splits (dedup first, then stratified split; test set is locked)
#    --include-synthetic is ONLY for smoke tests with the demo corpus
python -m src.split --input data/processed/emails.csv --outdir data/processed --include-synthetic

# 3. Train baseline A (text only) and baseline B (text + metadata)
python -m src.train --model text   --data data/processed --out models/baseline_a.joblib
python -m src.train --model hybrid --data data/processed --out models/baseline_b.joblib

# 4. Evaluate on validation (use --split test only once, in week 10)
python -m src.evaluate --model models/baseline_b.joblib --split val

#    Scenario stress set (RQ3)
python -m src.ingest --input data/synthetic/stress_set.csv --output data/processed/stress_set.csv
python -m src.evaluate --model models/baseline_b.joblib --file data/processed/stress_set.csv

# 5. Run the local dashboard
streamlit run app/dashboard.py
```

**Reproduce every number and figure in the report with one command:**

```bash
python scripts/run_experiments.py      # ~15 s on a laptop; writes reports/
```

Run the tests with `pytest`. GitHub Actions runs them plus a synthetic smoke test on every push.

All current results come from a synthetic corpus (1,600 generated emails in two writing styles, with hard cases and 2% label noise). They demonstrate the method, not real-world accuracy; rerun on approved public data before drawing conclusions.

## Repository layout

```
data/raw/          real datasets, never committed (see .gitignore)
data/processed/    de-identified records and split files (not committed)
data/synthetic/    synthetic corpus and scenario stress set, every row marked SYNTHETIC
src/ingest.py      safe parsing, record schema, de-identification
src/split.py       deduplication and stratified train/val/test split
src/features.py    URL, sender, workflow-cue and missingness features
src/model.py       pipelines, scoring, decision bands, explanations
src/train.py       baseline A (TF-IDF + LR), baseline B (hybrid), random forest
scripts/           synthetic data generator, run_experiments.py (full evaluation)
src/evaluate.py    precision, recall, F1, FPR, PR-AUC, PR curve, thresholds
app/dashboard.py   Streamlit analyst view, local only
models/            saved .joblib pipelines (not committed)
reports/           metrics JSON and figures
docs/              data card, model card, threat scenarios, roadmap
tests/             unit tests
```

## Record schema

| Field | Notes |
| --- | --- |
| `id` | anonymous message ID |
| `label` | 1 = phishing, 0 = legitimate |
| `subject`, `body` | plain text only; HTML is stripped, never rendered |
| `sender_domain`, `reply_to_domain` | domains only, no local parts |
| `urls` | hostnames as text, extracted without visiting them |
| `spf`, `dkim`, `dmarc` | `pass` / `fail` / `unknown` (missing is `unknown`, never `fail`) |
| `source` | dataset of origin, used for source-separated holdouts |
| `synthetic` | `True` for constructed test cases |

## Research questions

- **RQ1** How well does TF-IDF + logistic regression separate phishing from legitimate email?
- **RQ2** Do URL, sender and authentication features improve on text alone?
- **RQ3** How does performance change on hand-written scenarios and on a held-out source?
- **RQ4** Which threshold balances high phishing recall with manageable false alarms?

## Team

Student IDs: 1133550, 1133558

| Role | Owner |
| --- | --- |
| S1 · Research and threat modelling | _TBD_ |
| S2 · Data engineering and privacy | _TBD_ |
| S3 · ML training and metrics | _TBD_ |
| S4 · UI, integration and docs | _TBD_ |

Course: Smart Manufacturing, IBPI · Instructor: Professor Ihsan Ullah

## Responsible use

See [docs/data_card.md](docs/data_card.md) and [docs/model_card.md](docs/model_card.md). Only public, licensed, synthetic or consented de-identified data may be used. Screenshots and demos use synthetic emails only.
