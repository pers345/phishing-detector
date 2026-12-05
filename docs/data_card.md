# Data card

_Owner: S2 · Draft in W3–W4 · Finalise at Gate 2_

## Sources

| Source | Licence / terms | Fields available | Label meaning | Date range | Rows used | Phishing share | Approved by |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SpamAssassin public corpus | _to verify_ | | spam/ham, **not** phishing; audit before use | | | | |
| _Phishing corpus (TBD)_ | | | | | | | |
| Enron (legitimate business mail) | _to verify_ | | legitimate | | | | |
| Synthetic demo corpus (`data/synthetic/sample_emails.csv`) | own work | all | constructed | 2026 | smoke tests only | 30% | team |
| Synthetic stress set (`data/synthetic/stress_set.csv`) | own work | all | constructed scenarios | 2026 | stress tests only | 4 of 7 | team |

## Processing

1. Parsed as text with Python's `email` package; HTML stripped, never rendered; attachments counted, never opened; links recorded as hostnames, never visited.
2. De-identified: email local parts, phone numbers, IBAN and account numbers masked (`src/ingest.py`).
3. Duplicates and near-duplicates removed before splitting (`src/split.py`).
4. Stratified 70 / 15 / 15 split with seed 42; optional whole-source holdout.
5. Test set hash recorded in `data/processed/test.sha256`.

## Exclusions

| What was excluded | Why | Count |
| --- | --- | --- |
| | | |

## Known gaps and caveats

- No genuine manufacturing corpus; domain performance is measured only on synthetic scenarios.
- Generic spam is not phishing; relabelling decisions are listed above.
- Authentication headers are often missing; missing values are encoded as `unknown`.
