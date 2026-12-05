"""Generate the SYNTHETIC demo corpus and manufacturing stress set.

Every message here is invented and marked synthetic=True. Company names use
the reserved .example domain. These files exist so the pipeline can run end
to end before real datasets are approved; they are not observations and
must never be reported as real results.

Outputs:
  data/synthetic/sample_emails.csv  - small mixed corpus for smoke tests
  data/synthetic/stress_set.csv     - manufacturing workflow scenarios (RQ3)
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

rng = random.Random(42)
OUT = Path(__file__).resolve().parents[1] / "data" / "synthetic"

SUPPLIERS = ["acme-bearings", "nordic-castings", "delta-fasteners", "orion-plastics", "kestrel-electronics", "summit-steel"]
PARTS = ["M8 hex bolts", "bearing housings", "PCB assemblies", "aluminium castings", "injection-moulded covers", "steel brackets"]
PEOPLE = ["procurement", "accounts payable", "the maintenance team", "quality", "logistics"]


def sup():
    s = rng.choice(SUPPLIERS)
    return s, f"{s}.example"


def legit():
    s, d = sup()
    part, po, n = rng.choice(PARTS), rng.randint(40000, 49999), rng.randint(100, 5000)
    templates = [
        (f"Quotation for {part} - RFQ {po}",
         f"Hello,\nPlease find our quotation for {n} pcs of {part} as requested in RFQ {po}. Lead time is 4 weeks. "
         f"Prices are valid for 30 days. Let us know if you need drawings.\nBest regards,\nSales, {s}"),
        (f"Shipment confirmation PO {po}",
         f"Hi,\nPO {po} for {n} {part} left our warehouse today. Tracking details are in the attached packing list. "
         f"Expected arrival at your dock is next Tuesday.\nLogistics, {s}"),
        (f"Invoice for PO {po}",
         f"Dear accounts payable,\nAttached is the invoice for PO {po}. Payment terms are net 60 to the account already on file. "
         f"No change to our banking details.\nFinance, {s}"),
        (f"Updated drawing rev C for {part}",
         f"Hello quality team,\nWe uploaded revision C of the {part} drawing to the shared supplier portal you already use. "
         f"Tolerances on the mounting holes changed. Please confirm receipt at the next weekly call.\nEngineering, {s}"),
        (f"Planned maintenance on line 3",
         f"Team,\nLine 3 will be down for preventive maintenance on Saturday 06:00-14:00. Spindle bearings will be replaced. "
         f"Contact the plant engineering office with questions.\nPlant Engineering"),
    ]
    subj, body = rng.choice(templates)
    sender = f"contact@{d}" if "Plant" not in body else "eng@factory.example"
    return dict(label=0, subject=subj, body=body, sender=sender, reply_to=sender,
                spf="pass", dkim="pass", dmarc=rng.choice(["pass", "unknown"]),
                n_attachments=rng.choice([0, 1]))


def phish():
    s, d = sup()
    fake = rng.choice([d.replace("-", ""), d.replace("s.", "z."), d.replace(".example", "-portal.example"), "gmail.com"])
    po, part = rng.randint(40000, 49999), rng.choice(PARTS)
    host = rng.choice(["bit.ly/3xQ" + str(po), "203.0.113." + str(rng.randint(2, 250)) + "/login",
                       f"secure-{s}.example/verify", "docs-share.example/po" + str(po)])
    templates = [
        (f"URGENT: updated bank details before today's payment",
         f"Dear accounts payable,\nDue to an audit our bank account has changed. Please update the payment details for PO {po} "
         f"immediately and use the new account below for the outstanding invoice. Keep this confidential until the audit ends.\n"
         f"New IBAN: DE89 3704 0044 0532 0130 00\nFinance, {s}"),
        (f"Purchase order {po} - action required",
         f"Hello,\nPlease review the attached purchase order {po} for {part} and confirm within 24 hours. "
         f"Sign in to view the document: http://{host}\nRegards"),
        (f"Your shipment is on hold at customs",
         f"Your consignment of {part} is on hold pending customs payment. Confirm your credentials at http://{host} "
         f"today or the delivery will be returned."),
        (f"Critical firmware update for CNC controllers",
         f"Maintenance notice: a critical update must be installed on all CNC controllers today. "
         f"Download the update here http://{host} and log in with your plant account to verify."),
        (f"Request from the CEO - confidential",
         f"I need you to process a supplier payment of 48,500 EUR today. I'm in meetings, do not discuss this with anyone. "
         f"Reply with confirmation as soon as it is done."),
    ]
    subj, body = rng.choice(templates)
    return dict(label=1, subject=subj, body=body, sender=f"billing@{fake}",
                reply_to=rng.choice([f"billing@{fake}", "payments.desk@gmail.com"]),
                spf=rng.choice(["fail", "softfail", "unknown", "pass"]),
                dkim=rng.choice(["fail", "unknown", "pass"]), dmarc=rng.choice(["fail", "unknown"]),
                n_attachments=rng.choice([0, 0, 1]))


def stress_set():
    """Hand-written manufacturing scenarios (proposal 5.4), including benign look-alikes."""
    rows = [
        (1, "invoice_fraud", "Revised remittance details for invoice INV-2207",
         "Dear AP team, please note our new bank account for all future payments, effective immediately. Update your records before Friday's payment run.",
         "accounts@summitsteel.example", "ap.summit@gmail.com", "fail", "unknown", "fail"),
        (1, "credential_request", "PO 48812 shared with you",
         "A purchase order document has been shared with you. Sign in with your company email and password to open it: http://198.51.100.23/po",
         "noreply@docs-share.example", "", "unknown", "unknown", "unknown"),
        (1, "logistics_urgency", "Delivery suspended - confirm address",
         "Your parcel of bearing housings is held at the depot. Confirm your login at http://bit.ly/4dLv22 within 24 hours to avoid return.",
         "track@parcel-notify.example", "", "softfail", "unknown", "unknown"),
        (1, "domain_impersonation", "Quotation follow-up RFQ 41120",
         "Hello, following up on RFQ 41120. Please download our updated price list and log in to the supplier portal to confirm: http://acme-bearlngs.example/portal",
         "sales@acme-bearlngs.example", "sales@acme-bearlngs.example", "pass", "pass", "unknown"),
        (0, "benign_payment_update", "Notice: bank change confirmed by phone",
         "As discussed on our call with your procurement manager on Monday, our bank changes from next quarter. Our signed letter was sent by post; please verify it through your normal callback procedure.",
         "finance@nordic-castings.example", "finance@nordic-castings.example", "pass", "pass", "pass"),
        (0, "benign_urgent_po", "Urgent: PO 47710 needed today for line restart",
         "Hi, line 2 is waiting on brackets. Can you release PO 47710 today? Specs are unchanged from the last order. Thanks, Production Planning",
         "planning@factory.example", "planning@factory.example", "pass", "pass", "pass"),
        (0, "benign_shipment_delay", "Shipment delayed one day",
         "Hello, the truck for PO 45001 is delayed by one day due to weather. New ETA Thursday morning. No action needed.",
         "logistics@delta-fasteners.example", "logistics@delta-fasteners.example", "pass", "pass", "unknown"),
    ]
    cols = ["label", "scenario", "subject", "body", "sender", "reply_to", "spf", "dkim", "dmarc"]
    df = pd.DataFrame(rows, columns=cols)
    df["source"], df["synthetic"], df["n_attachments"] = "stress_set", True, 0
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [legit() for _ in range(140)] + [phish() for _ in range(60)]
    rng.shuffle(rows)
    demo = pd.DataFrame(rows)
    demo["source"], demo["synthetic"] = "demo", True
    demo.to_csv(OUT / "sample_emails.csv", index=False)
    stress_set().to_csv(OUT / "stress_set.csv", index=False)
    print(f"Wrote {len(demo)} demo rows and {len(stress_set())} stress-set rows to {OUT}")


if __name__ == "__main__":
    main()
