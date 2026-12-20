import pandas as pd

from src.features import FEATURE_NAMES, MetadataFeatures, explain_metadata
from src.ingest import build_record, deidentify, domain_of, extract_hosts, normalise_auth
from src.model import band, build_pipeline, prepare
from src.split import dedupe


def test_domain_only():
    assert domain_of("Jane Doe <jane.doe@Acme.example>") == "acme.example"
    assert domain_of(None) == ""


def test_urls_are_text_only():
    hosts = extract_hosts("go to http://203.0.113.5/login and www.bit.ly/x")
    assert hosts == ["203.0.113.5", "www.bit.ly"]


def test_deidentify_masks_identifiers():
    out = deidentify("Call +886 2 1234 5678, mail jane@acme.example, IBAN DE89 3704 0044 0532 0130 00")
    assert "1234" not in out and "jane" not in out and "3704" not in out
    assert "acme.example" in out  # domain kept as a signal


def test_missing_auth_is_unknown_not_fail():
    assert normalise_auth(None) == "unknown"
    assert normalise_auth("FAIL") == "fail"


def test_metadata_features_shape_and_cues():
    rec = build_record(1, "Urgent: new bank account", "Update the payment details immediately http://bit.ly/x",
                       "a@northbank.example", "b@gmail.com")
    X = MetadataFeatures().fit(pd.DataFrame([rec])).transform(pd.DataFrame([rec]))
    assert X.shape == (1, len(FEATURE_NAMES))
    cues = explain_metadata(rec)
    assert "Reply-To domain differs from sender domain" in cues
    assert "Link uses a URL shortener" in cues


def test_dedupe_removes_near_duplicates():
    df = pd.DataFrame({"subject": ["Order 123", "Order 456", "Hello"], "body": ["Shipped today", "Shipped today", "x"], "label": [0, 0, 0]})
    assert len(dedupe(df)) == 2


def test_models_fit_and_score():
    rows = [build_record(i % 2, f"Invoice {i}" if i % 2 == 0 else "Verify your password now",
                         "Payment terms net 60." if i % 2 == 0 else "Log in at http://203.0.113.9 immediately",
                         "x@acme.example" if i % 2 == 0 else "x@acrne.example") for i in range(20)]
    df = pd.DataFrame(rows)
    for kind in ("text", "hybrid", "meta_rf"):
        pipe = build_pipeline(kind).fit(prepare(df), df["label"])
        s = pipe.predict_proba(prepare(df))[:, 1]
        assert ((s >= 0) & (s <= 1)).all()


def test_band():
    th = {"review": 0.4, "high": 0.8}
    assert band(0.9, th) == "High priority review"
    assert band(0.5, th) == "Review"
    assert band(0.1, th) == "Lower risk"


def test_missing_reply_to_is_not_a_mismatch():
    rec = build_record(1, "Hi", "Body", "a@northbank.example")
    rec["reply_to_domain"] = float("nan")  # as read back from a CSV
    assert "Reply-To domain differs from sender domain" not in explain_metadata(rec)
