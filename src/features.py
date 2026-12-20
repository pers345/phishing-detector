"""Structured (non-text) features for the hybrid model.

These are context signals, not proof of fraud: legitimate business and
personal mail often has external domains, attachments and payment wording too.
Missing metadata is encoded explicitly, never treated as benign or malicious.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FREE_MAIL = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "live.com", "aol.com",
    "icloud.com", "proton.me", "protonmail.com", "gmx.com", "mail.com", "qq.com", "163.com",
}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy", "tiny.cc"}
IP_HOST_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")

# Common phishing cues (proposal section 4.3). Used as features, never as rules.
CUES = {
    "cue_payment_change": r"\b(new|updated?|changed?|revised)\b.{0,40}\b(bank|account|payment details|remittance|iban|salary|direct deposit)\b",
    "cue_urgency": r"\b(urgent|immediately|asap|within 24 hours|today|final notice|overdue)\b",
    "cue_credentials": r"\b(password|log ?in|sign ?in|verify your|confirm your|credentials|re-?activate)\b",
    "cue_account_suspension": r"\b(suspended|locked|disabled|closed|unusual activity|unauthori[sz]ed)\b",
    "cue_invoice": r"\b(invoice|remittance|payment due|outstanding balance)\b",
    "cue_delivery_fee": r"\b(parcel|delivery|package|customs|shipment)\b.{0,60}\b(fee|charge|pay|failed|held)\b",
    "cue_prize_reward": r"\b(congratulations|you have won|winner|prize|claim your|refund of|gift cards?)\b",
    "cue_secrecy": r"\b(confidential|do not (tell|share|discuss)|keep this between)\b",
}
_CUE_RES = {k: re.compile(v, re.I | re.S) for k, v in CUES.items()}

FEATURE_NAMES = [
    "n_urls", "has_ip_url", "has_shortener", "url_domain_mismatch",
    "reply_to_mismatch", "reply_to_missing", "sender_free_mail", "sender_lookalike",
    "n_attachments", "spf_fail", "dkim_fail", "dmarc_fail", "auth_unknown",
    *CUES.keys(),
]


def _base(domain: str) -> str:
    parts = (domain or "").lower().split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else domain or ""


def lookalike(sender: str, known: list[str]) -> int:
    """1 if the sender domain is very similar, but not equal, to a known domain."""
    s = _base(sender)
    if not s:
        return 0
    for k in known:
        k = _base(k)
        if s != k and SequenceMatcher(None, s, k).ratio() >= 0.85:
            return 1
    return 0


def row_features(row: dict, known_domains: list[str]) -> list[float]:
    hosts = str(row.get("urls") or "").split()
    sender = str(row.get("sender_domain") or "")
    reply = str(row.get("reply_to_domain") or "")
    sender = "" if sender == "nan" else sender  # empty CSV cells arrive as NaN
    reply = "" if reply == "nan" else reply
    text = f"{row.get('subject', '')} {row.get('body', '')}"
    auth = [str(row.get(k, "unknown")) for k in ("spf", "dkim", "dmarc")]
    feats = [
        len(hosts),
        int(any(IP_HOST_RE.match(h) for h in hosts)),
        int(any(_base(h) in SHORTENERS for h in hosts)),
        int(bool(sender) and any(_base(h) != _base(sender) for h in hosts)),
        int(bool(reply) and bool(sender) and _base(reply) != _base(sender)),
        int(not reply or reply == "nan"),
        int(_base(sender) in FREE_MAIL),
        lookalike(sender, known_domains),
        float(row.get("n_attachments") or 0),
        int(auth[0] in ("fail", "softfail")),
        int(auth[1] == "fail"),
        int(auth[2] == "fail"),
        int(all(a == "unknown" for a in auth)),
    ]
    feats += [int(bool(rx.search(text))) for rx in _CUE_RES.values()]
    return feats


class MetadataFeatures(BaseEstimator, TransformerMixin):
    """sklearn transformer: DataFrame of records -> numeric feature matrix.

    `known_domains` is learned from legitimate training mail so the
    look-alike check compares senders against domains seen in legitimate mail.
    """

    def __init__(self, max_known: int = 200):
        self.max_known = max_known

    def fit(self, X: pd.DataFrame, y=None):
        if y is not None:
            legit = X.loc[np.asarray(y) == 0, "sender_domain"].dropna()
        else:
            legit = X["sender_domain"].dropna()
        self.known_domains_ = legit.map(_base).value_counts().head(self.max_known).index.tolist()
        return self

    def transform(self, X: pd.DataFrame):
        rows = X.to_dict("records")
        return np.array([row_features(r, self.known_domains_) for r in rows], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)


def explain_metadata(row: dict) -> list[str]:
    """Human-readable warning cues for the dashboard (indicative, not proof)."""
    f = dict(zip(FEATURE_NAMES, row_features(row, [])))
    msgs = {
        "reply_to_mismatch": "Reply-To domain differs from sender domain",
        "has_ip_url": "Link points to a raw IP address",
        "has_shortener": "Link uses a URL shortener",
        "url_domain_mismatch": "Link domain differs from sender domain",
        "sender_free_mail": "Sender uses a free-mail domain",
        "spf_fail": "SPF check failed",
        "dkim_fail": "DKIM check failed",
        "dmarc_fail": "DMARC check failed",
        "cue_payment_change": "Asks to change bank or payment details",
        "cue_urgency": "Urgency or deadline pressure",
        "cue_credentials": "Asks for login or credentials",
        "cue_account_suspension": "Claims the account is suspended or locked",
        "cue_delivery_fee": "Asks to pay a delivery or customs fee",
        "cue_prize_reward": "Promises a prize, refund or gift card",
        "cue_secrecy": "Asks for secrecy",
    }
    return [m for k, m in msgs.items() if f.get(k)]
