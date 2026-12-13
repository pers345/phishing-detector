"""Generate the SYNTHETIC evaluation corpus and manufacturing stress set.

Every message here is invented and marked synthetic=True. Organisations use
the reserved .example domain. These files let the pipeline run end to end
before real datasets are approved; they are not observations of real email
and must be reported as synthetic.

Design (so the task is not trivially separable):
- Messages are assembled from interchangeable sentence pools, so wording varies.
- Hard negatives: legitimate mail with urgency, payment and bank wording,
  links, free-mail senders and missing authentication results.
- Hard positives: business-email-compromise with no link, look-alike domains
  that pass SPF/DKIM, and calm, polite phishing.
- Two writing styles ("source_a", "source_b") with different phrasing pools,
  so a whole source can be held out to test cross-source shift (RQ3).
- 2% label noise, as found in real public corpora.

Outputs:
  data/synthetic/sample_emails.csv  - main corpus (both sources)
  data/synthetic/stress_set.csv     - hand-written manufacturing scenarios
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

SEED = 42
OUT = Path(__file__).resolve().parents[1] / "data" / "synthetic"

SUPPLIERS = ["acme-bearings", "nordic-castings", "delta-fasteners", "orion-plastics", "kestrel-electronics",
             "summit-steel", "pacific-gears", "lumen-optics", "vertex-hydraulics", "granite-tooling",
             "harbor-logistics", "atlas-polymers"]
PARTS = ["M8 hex bolts", "bearing housings", "PCB assemblies", "aluminium castings", "injection-moulded covers",
         "steel brackets", "hydraulic seals", "servo motors", "gear blanks", "optical sensors", "cable harnesses"]
FREE = ["gmail.com", "outlook.com", "yahoo.com", "hotmail.com"]
ROLES = ["Sales", "Finance", "Logistics", "Quality", "Engineering", "Accounts", "Customer Service"]


def lookalike(domain: str, rng: random.Random) -> str:
    name, tld = domain.split(".", 1)
    tricks = [
        lambda n: n.replace("-", ""),
        lambda n: n.replace("i", "l", 1) if "i" in n else n + "s",
        lambda n: n.replace("o", "0", 1) if "o" in n else n + "-co",
        lambda n: n + "-portal",
        lambda n: n.replace("m", "rn", 1) if "m" in n else n + "-group",
        lambda n: n[:-1] + n[-1] * 2,
    ]
    return rng.choice(tricks)(name) + "." + tld


# ---------- sentence pools, two styles ----------
POOLS = {
    "source_a": {
        "greet": ["Hello,", "Dear team,", "Hi,", "Good morning,", "Dear {dept},"],
        "legit": [
            "Please find our quotation for {n} pcs of {part} under RFQ {po}. Prices are valid for 30 days.",
            "PO {po} for {part} has been dispatched today and should reach your dock within {d} days.",
            "Attached is invoice {inv} for PO {po}. Payment terms remain net 60 to the account on file.",
            "We have released revision {rev} of the {part} drawing on the supplier portal you already use.",
            "Our quality report for lot {lot} of {part} is attached. All dimensions are within tolerance.",
            "Could you confirm the delivery schedule for the remaining {n} {part} on PO {po}?",
            "Line {line} will be down for preventive maintenance on Saturday from 06:00 to 14:00.",
            "As agreed in last week's call, the price for {part} increases by {pct}% from next quarter.",
            "The audit of our plant is scheduled for {day}. Please send the updated certificates beforehand.",
            "Thank you for the samples of {part}. Engineering will review them by {day}.",
        ],
        "legit_hard": [
            "URGENT: line {line} is stopped waiting for {part}. Please release PO {po} today if possible.",
            "Reminder: invoice {inv} is now overdue. Please arrange payment to our usual account this week.",
            "Our bank changes next quarter. Please verify the new details by calling your usual contact; a signed letter follows by post.",
            "Please log in to the supplier portal to update your ISO certificate before it expires on {day}.",
            "Final notice: the customs broker needs the commercial invoice for PO {po} today to release the shipment.",
            "Your password for the shared drawing portal expires in 7 days. Change it through the normal IT intranet page.",
            "Shipment of {part} is on hold at the port because of a typhoon warning. New ETA {day}; no action needed.",
        ],
        "phish": [
            "Due to an internal audit our bank account has changed. Use the new account below for invoice {inv} immediately.",
            "Please review the attached purchase order {po} and confirm within 24 hours. Sign in to view the document: {url}",
            "Your shipment of {part} is held at customs pending a fee. Confirm your login at {url} or it will be returned.",
            "A critical firmware update must be installed on all controllers today. Download it here: {url}",
            "Your mailbox has exceeded its quota. Verify your credentials at {url} to keep receiving supplier orders.",
            "Invoice {inv} is unpaid. To avoid suspension of deliveries, settle it today through our new payment portal {url}",
            "We noticed unusual activity on your supplier account. Re-activate access at {url} within 12 hours.",
        ],
        "phish_hard": [
            "I need you to process a supplier payment of {amt} EUR today. I am in meetings, so please keep this between us and reply when done.",
            "Kindly note our remittance details were updated last month. Please make sure payment for PO {po} goes to the new account.",
            "Following our call, please send me the latest price list and the bank letter for {part} so I can finalise the order.",
            "Could you share the drawings for {part} with our new engineering partner? They will contact you shortly.",
            "Please confirm who in your team approves payments above {amt} EUR. We are updating our vendor records.",
        ],
        "close": ["Best regards,\n{role}, {company}", "Regards,\n{role}", "Thanks,\n{role} team", "Kind regards,\n{company}"],
    },
    "source_b": {
        "greet": ["Hey there,", "Greetings,", "To whom it may concern,", "Hi all,"],
        "legit": [
            "Sharing the revised offer for {part}: {n} units, lead time {d} weeks, delivery DAP.",
            "Heads-up that order {po} left the warehouse; tracking will follow from the carrier.",
            "Billing statement {inv} for order {po} is enclosed, settlement per contract.",
            "New drawing rev {rev} for {part} uploaded; tolerances on the bore were tightened.",
            "Inspection results for batch {lot} look good, certificate attached.",
            "Can we move Thursday's supplier review to {day}? Same agenda.",
        ],
        "legit_hard": [
            "Time-sensitive: we need the signed order form for {po} back today to keep the production slot.",
            "Statement {inv} is past due; payment to the existing account would be appreciated.",
            "Please sign in to the vendor portal and confirm your tax form before {day}.",
        ],
        "phish": [
            "Action needed: your vendor profile is locked. Unlock it now at {url}",
            "Remittance instructions changed effective today; send all payments to the account in the attached letter.",
            "A document regarding order {po} was shared with you via secure link {url}, sign in with your work email.",
            "Customs clearance failed for {part}. Pay the release charge at {url} today.",
        ],
        "phish_hard": [
            "Quick favour: are you at your desk? I need a wire sent before end of day, details to follow. Do not discuss.",
            "Our accounts team moved banks; the new details are in the letter, please update before the next run.",
        ],
        "close": ["Cheers,\n{role}", "Sincerely,\n{company} {role}", "-- {role}"],
    },
}


def fill(t: str, rng: random.Random, company: str, url: str) -> str:
    return t.format(
        n=rng.randint(50, 8000), part=rng.choice(PARTS), po=rng.randint(40000, 49999),
        inv=f"INV-{rng.randint(1000, 9999)}", d=rng.randint(2, 9), rev=rng.choice("BCDEFG"),
        lot=f"L{rng.randint(100, 999)}", line=rng.randint(1, 6), pct=rng.randint(2, 9),
        day=rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "the 18th", "next week"]),
        amt=rng.choice(["18,400", "48,500", "92,000", "7,950"]), dept=rng.choice(["procurement", "accounts payable", "quality"]),
        role=rng.choice(ROLES), company=company.replace("-", " ").title(), url=url,
    )


def message(label: int, hard: bool, style: str, rng: random.Random) -> dict:
    P = POOLS[style]
    sup = rng.choice(SUPPLIERS)
    real = f"{sup}.example"
    if label == 0:
        sender = real if rng.random() > 0.08 else rng.choice(FREE)  # small firms do use free mail
        reply = sender if rng.random() > 0.1 else rng.choice([real, "sales." + real])
        url = rng.choice([f"https://portal.{real}/docs", f"https://www.{real}/rfq", "https://intranet.factory.example"])
        body = [rng.choice(P["legit_hard"] if hard else P["legit"])]
        if rng.random() < 0.5:
            body.append(rng.choice(P["legit"]))
        if rng.random() < 0.25:
            body.append("Link: {url}")
        auth = [rng.choice(["pass"] * 8 + ["unknown"] * 3 + ["softfail"]) for _ in range(3)]
    else:
        fake = lookalike(real, rng) if rng.random() < 0.7 else rng.choice(FREE)
        sender = fake
        reply = rng.choice([fake, fake, rng.choice(FREE)])
        url = rng.choice([f"http://203.0.113.{rng.randint(2, 250)}/login", f"https://bit.ly/{rng.randint(10**5, 10**6)}",
                          f"https://secure-{sup}.example/verify", f"https://docs-share.example/{rng.randint(1000, 9999)}",
                          f"https://{fake}/portal"])
        body = [rng.choice(P["phish_hard"] if hard else P["phish"])]
        if rng.random() < 0.4:
            body.insert(0, rng.choice(P["legit"]))  # camouflage with a normal sentence
        if hard:  # BEC and look-alikes often pass authentication
            auth = [rng.choice(["pass"] * 5 + ["unknown"] * 3 + ["fail"]) for _ in range(3)]
        else:
            auth = [rng.choice(["fail", "softfail", "unknown", "unknown", "pass"]) for _ in range(3)]
    text = rng.choice(P["greet"]) + "\n" + " ".join(body) + "\n" + rng.choice(P["close"])
    text = fill(text, rng, sup, url)
    first = fill(body[-1] if label else body[0], rng, sup, url)
    subj_words = first.split(".")[0].split(":")[0]
    if len(subj_words) > 70:
        subj_words = subj_words[:70].rsplit(" ", 1)[0]
    prefix = rng.choice(["", "", "RE: ", "FW: ", "Urgent: " if (label or hard) else ""])
    return dict(label=label, subject=prefix + subj_words, body=text,
                sender=f"{rng.choice(['info', 'sales', 'billing', 'j.chen', 'm.lopez', 'accounts'])}@{sender}",
                reply_to=f"reply@{reply}", spf=auth[0], dkim=auth[1], dmarc=auth[2],
                n_attachments=rng.choice([0, 0, 1, 1, 2]), source=style)


def corpus(rng: random.Random) -> pd.DataFrame:
    rows = []
    for style, n_legit, n_phish in [("source_a", 900, 300), ("source_b", 300, 100)]:
        for _ in range(n_legit):
            rows.append(message(0, rng.random() < 0.3, style, rng))
        for _ in range(n_phish):
            rows.append(message(1, rng.random() < 0.35, style, rng))
    df = pd.DataFrame(rows)
    flip = df.sample(frac=0.02, random_state=SEED).index  # label noise
    df.loc[flip, "label"] = 1 - df.loc[flip, "label"]
    df["synthetic"] = True
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def stress_set() -> pd.DataFrame:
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
        (1, "executive_impersonation", "Confidential request",
         "Are you available? I need a payment of 48,500 EUR processed to a new supplier today. I am travelling, so keep this between us and email me once done.",
         "ceo.office@gmail.com", "ceo.office@gmail.com", "pass", "pass", "unknown"),
        (1, "maintenance_update", "Mandatory PLC firmware patch",
         "Plant IT notice: a mandatory security patch for all PLCs must be installed tonight. Download the package from https://plant-patch.example/fw and log in with your plant account.",
         "it-notice@factory-support.example", "", "unknown", "unknown", "unknown"),
        (0, "benign_payment_update", "Notice: bank change confirmed by phone",
         "As discussed on our call with your procurement manager on Monday, our bank changes from next quarter. Our signed letter was sent by post; please verify it through your normal callback procedure.",
         "finance@nordic-castings.example", "finance@nordic-castings.example", "pass", "pass", "pass"),
        (0, "benign_urgent_po", "Urgent: PO 47710 needed today for line restart",
         "Hi, line 2 is waiting on brackets. Can you release PO 47710 today? Specs are unchanged from the last order. Thanks, Production Planning",
         "planning@factory.example", "planning@factory.example", "pass", "pass", "pass"),
        (0, "benign_shipment_delay", "Shipment delayed one day",
         "Hello, the truck for PO 45001 is delayed by one day due to weather. New ETA Thursday morning. No action needed.",
         "logistics@delta-fasteners.example", "logistics@delta-fasteners.example", "pass", "pass", "unknown"),
        (0, "benign_portal_login", "Annual supplier self-assessment",
         "Please log in to the supplier portal you normally use and complete the annual quality self-assessment by the 20th. Contact your buyer with questions.",
         "quality@factory.example", "quality@factory.example", "pass", "pass", "pass"),
    ]
    cols = ["label", "scenario", "subject", "body", "sender", "reply_to", "spf", "dkim", "dmarc"]
    df = pd.DataFrame(rows, columns=cols)
    df["source"], df["synthetic"], df["n_attachments"] = "stress_set", True, 0
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    df = corpus(rng)
    df.to_csv(OUT / "sample_emails.csv", index=False)
    stress_set().to_csv(OUT / "stress_set.csv", index=False)
    print(f"Wrote {len(df)} corpus rows ({int(df.label.sum())} phishing) and {len(stress_set())} stress-set rows to {OUT}")


if __name__ == "__main__":
    main()
