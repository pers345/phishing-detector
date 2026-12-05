# Threat scenarios

_Owner: S1 · W1–W2_

These are design scenarios, not incidents observed at a real factory. Each has at least one phishing example and, where useful, a benign look-alike in `data/synthetic/stress_set.csv`, because a good detector must not flag ordinary procurement mail.

| Scenario | What the attacker wants | Typical signals | Benign look-alike |
| --- | --- | --- | --- |
| Supplier bank-detail change | Redirect an invoice payment | New account wording, urgency, reply-to on free mail, failed SPF/DMARC | Bank change already confirmed by phone and letter |
| Purchase-order deception | Steal credentials | "Sign in to view the PO", link to IP address or shortener | Urgent internal PO release request |
| Logistics / customs hold | Steal credentials or a fee | Shipment "on hold", link, deadline | Genuine one-day delivery delay |
| Maintenance / quality alert | Malware or document theft | "Critical update", download link, plant-account login | Planned maintenance notice with no link |
| Executive / finance impersonation | Bypass approval | Secrecy, urgency, payment amount, no link | — |
| Look-alike supplier domain | Credentials or payment | Domain one character off a known supplier | — |
