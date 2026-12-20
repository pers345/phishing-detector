"""Generate the SYNTHETIC evaluation corpus and scenario stress set.

Every message here is invented and marked synthetic=True. Organisations use
the reserved .example domain. These files let the pipeline run end to end
before real datasets are approved; they are not observations of real email
and must be reported as synthetic.

The corpus covers everyday email that people and organisations receive:
banks, online shops, parcel delivery, account security, workplace and IT,
tax and government, payroll, subscriptions and prizes.

Design (so the task is not trivially separable):
- Messages are assembled from interchangeable sentence pools, so wording varies.
- Hard negatives: genuine security alerts, password resets the user asked for,
  real payment reminders, urgent requests from colleagues, links, free-mail
  senders and missing authentication results.
- Hard positives: boss impersonation with no link, payroll bank changes,
  look-alike domains that pass SPF/DKIM, and calm, polite phishing.
- Two writing styles ("source_a", "source_b") with different phrasing pools,
  so a whole source can be held out to test cross-source shift (RQ3).
- 2% label noise, as found in real public corpora.

Outputs:
  data/synthetic/sample_emails.csv  - main corpus (both sources)
  data/synthetic/stress_set.csv     - hand-written phishing and look-alike scenarios
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

SEED = 42
OUT = Path(__file__).resolve().parents[1] / "data" / "synthetic"

ORGS = ["northbank", "clearpay-bank", "swiftparcel", "metro-post", "shopwave", "brightcart", "streamly",
        "cloudmail", "unicampus", "civic-tax", "peoplehr", "techdesk", "fitclub", "travelnest"]
ITEMS = ["order", "parcel", "subscription", "account", "invoice", "booking", "membership", "payment",
         "statement", "refund", "delivery"]
FREE = ["gmail.com", "outlook.com", "yahoo.com", "hotmail.com"]
ROLES = ["Customer Service", "Support Team", "Billing", "Security Team", "IT Helpdesk", "HR", "Accounts"]


def lookalike(domain: str, rng: random.Random) -> str:
    name, tld = domain.split(".", 1)
    tricks = [
        lambda n: n.replace("-", ""),
        lambda n: n.replace("i", "l", 1) if "i" in n else n + "s",
        lambda n: n.replace("o", "0", 1) if "o" in n else n + "-co",
        lambda n: n + "-secure",
        lambda n: n.replace("m", "rn", 1) if "m" in n else n + "-online",
        lambda n: n[:-1] + n[-1] * 2,
    ]
    return rng.choice(tricks)(name) + "." + tld


# ---------- sentence pools, two styles ----------
POOLS = {
    "source_a": {
        "greet": ["Hello,", "Dear customer,", "Hi,", "Good morning,", "Dear {who},"],
        "legit": [
            "Thank you for your {item} {ref}. We will email you again when it ships.",
            "Your parcel {ref} is out for delivery today and should arrive within {d} hours.",
            "Your monthly statement for {month} is now available in the app.",
            "Your password was changed successfully on {day}. No further action is needed.",
            "The team meeting has moved to {day} at {hour}:00. The agenda is unchanged.",
            "Please find attached the minutes from {day}'s project review.",
            "Your {item} renews on the {date}th at the price shown in your account settings.",
            "The new leave policy is now on the intranet; please read it before {day}.",
            "Lecture {n} slides are now posted on the course page.",
            "Thank you for your feedback. Ticket {ref} has been closed.",
        ],
        "legit_hard": [
            "URGENT: the client needs the revised report today. Can you send it before {hour}:00?",
            "Reminder: your invoice {ref} is overdue. Please pay through your usual account this week.",
            "New sign-in to your account from a new device on {day}. If this was you, you can ignore this email.",
            "You asked to reset your password. The link expires in 30 minutes; ignore this email if you did not ask.",
            "Final notice: your {item} expires on {day}. Renew from the app if you want to keep it.",
            "Your parcel {ref} is delayed because of weather. The new delivery date is {day}; no action is needed.",
            "Payroll will run one day early this month because of the public holiday on {day}.",
        ],
        "phish": [
            "We have suspended your {item} after unusual activity. Verify your identity at {url} within 24 hours.",
            "Your parcel {ref} could not be delivered. Pay the redelivery fee of 1.99 at {url} today.",
            "You are eligible for a tax refund of {amt}. Submit your bank details at {url} to receive it.",
            "Your mailbox password expires today. Keep your current password by signing in at {url}",
            "Invoice {ref} is attached. To avoid late fees, settle it now through our new payment portal {url}",
            "Congratulations! You have won a {prize}. Claim it at {url} before midnight.",
            "A document has been shared with you. Sign in with your email and password to view it: {url}",
        ],
        "phish_hard": [
            "Are you free? I need you to buy {n} gift cards for a client today. I am in meetings, so keep this between us.",
            "I have changed banks. Please update my salary payment details before the next payroll run; I will send the new account.",
            "Following our call, please send me the signed contract and your bank letter so I can finish the payment.",
            "Could you share the staff contact list with our new recruitment partner? They will contact you shortly.",
            "Please confirm who in your team approves payments above {amt}. We are updating our vendor records.",
        ],
        "close": ["Best regards,\n{role}, {org}", "Regards,\n{role}", "Thanks,\n{role}", "Kind regards,\n{org}"],
    },
    "source_b": {
        "greet": ["Hey there,", "Greetings,", "To whom it may concern,", "Hi all,"],
        "legit": [
            "Order {ref} is confirmed; tracking details will follow by email.",
            "Heads-up that your {item} has been processed, see the app for details.",
            "Statement {ref} for {month} is enclosed, no action needed.",
            "Slides from {day}'s workshop are uploaded to the shared folder.",
            "Can we move Thursday's catch-up to {day}? Same agenda.",
            "Receipt for your {item} is attached for your records.",
        ],
        "legit_hard": [
            "Time-sensitive: we need the signed form back today to keep your booking.",
            "Statement {ref} is past due; payment through the usual method would be appreciated.",
            "Please sign in to the staff portal and confirm your tax details before {day}.",
        ],
        "phish": [
            "Action needed: your profile is locked. Unlock it now at {url}",
            "Payment instructions changed effective today; send all payments to the account in the attached letter.",
            "A file was shared with you via secure link {url}, sign in with your work email.",
            "Delivery attempt failed for {ref}. Pay the customs charge at {url} today.",
        ],
        "phish_hard": [
            "Quick favour: are you at your desk? I need a transfer sent before end of day, details to follow. Do not discuss.",
            "Our accounts team moved banks; the new details are in the letter, please update before the next run.",
        ],
        "close": ["Cheers,\n{role}", "Sincerely,\n{org} {role}", "-- {role}"],
    },
}


def fill(t: str, rng: random.Random, org: str, url: str) -> str:
    return t.format(
        n=rng.randint(2, 12), item=rng.choice(ITEMS), ref=f"#{rng.randint(10000, 99999)}", d=rng.randint(2, 9),
        month=rng.choice(["January", "March", "May", "August", "October", "November"]),
        day=rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "the 18th", "next week"]),
        hour=rng.randint(9, 17), date=rng.randint(4, 28), amt=rng.choice(["$284.50", "EUR 1,250", "$4,800", "$795"]),
        prize=rng.choice(["new smartphone", "$500 voucher", "free holiday", "laptop"]),
        who=rng.choice(["member", "student", "colleague", "account holder"]),
        role=rng.choice(ROLES), org=org.replace("-", " ").title(), url=url,
    )


def message(label: int, hard: bool, style: str, rng: random.Random) -> dict:
    P = POOLS[style]
    org = rng.choice(ORGS)
    real = f"{org}.example"
    if label == 0:
        sender = real if rng.random() > 0.08 else rng.choice(FREE)  # people and small clubs do use free mail
        reply = sender if rng.random() > 0.1 else rng.choice([real, "support." + real])
        url = rng.choice([f"https://www.{real}/account", f"https://app.{real}/orders", "https://intranet.company.example"])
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
                          f"https://secure-{org}.example/verify", f"https://docs-share.example/{rng.randint(1000, 9999)}",
                          f"https://{fake}/account"])
        body = [rng.choice(P["phish_hard"] if hard else P["phish"])]
        if rng.random() < 0.4:
            body.insert(0, rng.choice(P["legit"]))  # camouflage with a normal sentence
        if hard:  # impersonation and look-alikes often pass authentication
            auth = [rng.choice(["pass"] * 5 + ["unknown"] * 3 + ["fail"]) for _ in range(3)]
        else:
            auth = [rng.choice(["fail", "softfail", "unknown", "unknown", "pass"]) for _ in range(3)]
    text = rng.choice(P["greet"]) + "\n" + " ".join(body) + "\n" + rng.choice(P["close"])
    text = fill(text, rng, org, url)
    first = fill(body[-1] if label else body[0], rng, org, url)
    subj = first.split(".")[0].split(":")[0]
    if len(subj) > 70:
        subj = subj[:70].rsplit(" ", 1)[0]
    prefix = rng.choice(["", "", "RE: ", "FW: ", "Urgent: " if (label or hard) else ""])
    return dict(label=label, subject=prefix + subj, body=text,
                sender=f"{rng.choice(['info', 'support', 'billing', 'no-reply', 'j.chen', 'm.lopez', 'accounts'])}@{sender}",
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
    """Hand-written phishing scenarios, including genuine look-alikes."""
    rows = [
        (1, "account_suspension", "Your account has been suspended",
         "We detected unusual activity and suspended your online banking. Verify your identity within 24 hours at http://198.51.100.23/verify or your account will be closed.",
         "security@northbannk.example", "", "fail", "unknown", "fail"),
        (1, "parcel_fee", "Delivery attempt failed - action required",
         "We could not deliver your parcel. Pay the 1.99 redelivery fee at https://bit.ly/4dLv22 today or it will be returned to sender.",
         "notify@swiftparcel-secure.example", "", "softfail", "unknown", "unknown"),
        (1, "tax_refund", "You are due a tax refund",
         "Our records show you overpaid tax last year. Submit your card details at https://civic-tax-refund.example/claim to receive $284.50 within 3 days.",
         "refunds@civictax.example", "refunds@gmail.com", "fail", "fail", "unknown"),
        (1, "lookalike_document", "Contract shared with you",
         "Hello, I have shared the updated contract with you. Please sign in with your email and password to review it: https://cloudrnail.example/share",
         "docs@cloudrnail.example", "docs@cloudrnail.example", "pass", "pass", "unknown"),
        (1, "boss_gift_cards", "Quick favour",
         "Are you available? I need you to buy six $100 gift cards for a client today. I am in meetings, so keep this between us and email me the codes once done.",
         "director.office@gmail.com", "director.office@gmail.com", "pass", "pass", "unknown"),
        (1, "payroll_change", "Update my direct deposit",
         "Hi, I have changed banks. Please update my salary account before Friday's payroll run. I will send the new account number once you confirm.",
         "m.lopez.hr@outlook.com", "m.lopez.hr@outlook.com", "pass", "pass", "unknown"),
        (0, "genuine_signin_alert", "New sign-in to your account",
         "We noticed a new sign-in to your account from a new device on Tuesday. If this was you, you can ignore this email. If not, open the app and change your password.",
         "no-reply@northbank.example", "no-reply@northbank.example", "pass", "pass", "pass"),
        (0, "requested_password_reset", "Reset your password",
         "You asked to reset your password. Use the link in the app within 30 minutes. If you did not ask for this, ignore this email; your password will not change.",
         "security@cloudmail.example", "security@cloudmail.example", "pass", "pass", "pass"),
        (0, "renewal_reminder", "Your subscription renews soon",
         "Your annual subscription renews on the 28th at the price shown in your account settings. You can cancel any time before then in the app.",
         "billing@streamly.example", "billing@streamly.example", "pass", "pass", "unknown"),
        (0, "it_maintenance", "Planned email maintenance on Saturday",
         "Email will be unavailable on Saturday from 06:00 to 08:00 for planned maintenance. You do not need to do anything. Contact the IT helpdesk with questions.",
         "it@company.example", "it@company.example", "pass", "pass", "pass"),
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
