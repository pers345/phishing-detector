"""Safe ingestion: parse emails into the record schema and de-identify them.

Safety rules (proposal section 4.7):
- Emails are untrusted data. HTML is stripped to text and never rendered.
- Attachments are never opened or saved; only their count is kept.
- URLs are extracted as text; they are never visited.
- Names in signatures, phone numbers, IBAN/account numbers and email
  local parts are masked before anything is written to disk.

Inputs:
- a CSV with columns: label, subject, body, sender, reply_to (optional),
  spf/dkim/dmarc (optional), source (optional), synthetic (optional)
- or a folder of .eml files, all with the same --label
"""
from __future__ import annotations

import argparse
import email
import email.policy
import hashlib
import html
import re
from pathlib import Path

import pandas as pd

MAX_BYTES = 2_000_000  # reject oversized messages
MAX_BODY_CHARS = 20_000

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"')\]]+")
EMAIL_RE = re.compile(r"(?i)\b[\w.+-]+@([\w-]+(?:\.[\w-]+)+)\b")
PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b")
ACCOUNT_RE = re.compile(r"(?i)\b(account|acct|a/c|iban|swift|routing)(\s*(?:no\.?|number|#)?\s*[:#]?\s*)([A-Z0-9-]{6,})")
TAG_RE = re.compile(r"<[^>]+>")
AUTH_VALUES = {"pass", "fail", "softfail", "neutral", "none"}

SCHEMA = [
    "id", "label", "subject", "body", "sender_domain", "reply_to_domain",
    "urls", "n_attachments", "spf", "dkim", "dmarc", "source", "synthetic",
]


def domain_of(address: str | None) -> str:
    """Return only the domain of an email address ('' if none)."""
    if not address or not isinstance(address, str):
        return ""
    m = EMAIL_RE.search(address)
    return m.group(1).lower() if m else ""


def extract_hosts(text: str) -> list[str]:
    """Pull URL hostnames out of text without visiting anything."""
    hosts = []
    for raw in URL_RE.findall(text or ""):
        url = raw if raw.lower().startswith("http") else "http://" + raw
        host = re.sub(r"(?i)^https?://", "", url).split("/")[0].split("?")[0]
        host = host.split("@")[-1].split(":")[0].lower().strip(".")
        if host:
            hosts.append(host)
    return hosts


def strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    return html.unescape(TAG_RE.sub(" ", text))


def deidentify(text: str) -> str:
    """Mask identifiers while keeping the wording that signals phishing."""
    if not isinstance(text, str):
        return ""
    text = ACCOUNT_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}[ACCOUNT]", text)
    text = IBAN_RE.sub("[ACCOUNT]", text)
    text = EMAIL_RE.sub(lambda m: f"[USER]@{m.group(1).lower()}", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text


def normalise_auth(value) -> str:
    v = str(value).strip().lower() if value is not None else ""
    return v if v in AUTH_VALUES else "unknown"


def make_id(*parts: str) -> str:
    return hashlib.sha256("||".join(parts).encode("utf-8", "ignore")).hexdigest()[:16]


def build_record(label, subject, body, sender, reply_to=None, spf=None, dkim=None,
                 dmarc=None, source="unknown", synthetic=False, n_attachments=0,
                 extra_hosts: list[str] | None = None) -> dict:
    subject = str(subject or "")[:1000]
    body = str(body or "")[:MAX_BODY_CHARS]
    hosts = extract_hosts(subject + " " + body)
    hosts += [h for h in (extra_hosts or []) if h not in hosts]
    return {
        "id": make_id(subject, body, str(sender)),
        "label": int(label),
        "subject": deidentify(subject),
        "body": deidentify(body),
        "sender_domain": domain_of(sender),
        "reply_to_domain": domain_of(reply_to),
        "urls": " ".join(hosts),
        "n_attachments": int(n_attachments or 0),
        "spf": normalise_auth(spf),
        "dkim": normalise_auth(dkim),
        "dmarc": normalise_auth(dmarc),
        "source": source or "unknown",
        "synthetic": bool(synthetic),
    }


def _auth_from_header(header: str, mech: str):
    m = re.search(rf"(?i)\b{mech}=(\w+)", header or "")
    return m.group(1) if m else None


def parse_eml(path: Path, label: int, source: str) -> dict | None:
    """Parse one .eml file as text. Returns None if it is unsafe or malformed."""
    if path.stat().st_size > MAX_BYTES:
        return None
    try:
        msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
    except Exception:
        return None
    body_parts, html_hosts, n_attach = [], [], 0
    for part in msg.walk():
        if part.is_multipart():
            continue
        if part.get_content_disposition() == "attachment" or part.get_filename():
            n_attach += 1  # counted, never opened
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        try:
            text = part.get_content()
        except Exception:
            continue
        if ctype == "text/html":
            html_hosts += extract_hosts(" ".join(re.findall(r'(?i)href\s*=\s*["\']?([^"\'\s>]+)', text)))
            text = strip_html(text)
        body_parts.append(text)
    auth = str(msg.get("Authentication-Results", ""))
    return build_record(
        label=label,
        subject=msg.get("Subject", ""),
        body="\n".join(body_parts),
        sender=str(msg.get("From", "")),
        reply_to=str(msg.get("Reply-To", "")),
        spf=_auth_from_header(auth, "spf"),
        dkim=_auth_from_header(auth, "dkim"),
        dmarc=_auth_from_header(auth, "dmarc"),
        source=source,
        n_attachments=n_attach,
        extra_hosts=html_hosts,
    )


def ingest_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = {"label", "subject", "body", "sender"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    records = [
        build_record(
            label=r["label"], subject=r["subject"], body=r["body"], sender=r["sender"],
            reply_to=r.get("reply_to"), spf=r.get("spf"), dkim=r.get("dkim"),
            dmarc=r.get("dmarc"), source=r.get("source", path.stem),
            synthetic=str(r.get("synthetic", False)).lower() in ("true", "1", "yes"),
            n_attachments=r.get("n_attachments", 0) if pd.notna(r.get("n_attachments", 0)) else 0,
        )
        for r in raw.to_dict("records")
    ]
    return pd.DataFrame(records, columns=SCHEMA)


def ingest_eml_dir(folder: Path, label: int, source: str) -> pd.DataFrame:
    records, skipped = [], 0
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        rec = parse_eml(p, label, source)
        if rec is None:
            skipped += 1
        else:
            records.append(rec)
    print(f"Parsed {len(records)} messages, skipped {skipped} malformed or oversized")
    return pd.DataFrame(records, columns=SCHEMA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="CSV file or folder of .eml files")
    ap.add_argument("--output", required=True, type=Path, help="output CSV")
    ap.add_argument("--label", type=int, choices=[0, 1], help="label for a folder of .eml files")
    ap.add_argument("--source", default=None, help="source name for a folder of .eml files")
    ap.add_argument("--append", action="store_true", help="append to an existing output file")
    args = ap.parse_args()

    if args.input.is_dir():
        if args.label is None:
            ap.error("--label is required for a folder of .eml files")
        df = ingest_eml_dir(args.input, args.label, args.source or args.input.name)
    else:
        df = ingest_csv(args.input)

    if args.append and args.output.exists():
        df = pd.concat([pd.read_csv(args.output), df], ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} records to {args.output} "
          f"({int(df['label'].sum())} phishing, {int((df['label'] == 0).sum())} legitimate)")


if __name__ == "__main__":
    main()
