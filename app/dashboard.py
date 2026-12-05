"""Local analyst dashboard. Run with:  streamlit run app/dashboard.py

Runs on this machine only. It never connects to an inbox, never opens
attachments, never renders email HTML and never visits links.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import explain_metadata  # noqa: E402
from src.ingest import build_record, ingest_csv, parse_eml  # noqa: E402
from src.model import band, load_bundle, score, top_terms  # noqa: E402

MAX_UPLOAD_MB = 2
MAX_BATCH = 500

st.set_page_config(page_title="Phishing risk review", layout="wide")
st.title("Phishing risk review")
st.warning("Prototype. Scores are review recommendations and can be wrong. "
           "Never delete or act on a message based on the score alone.")

models = sorted((ROOT / "models").glob("*.joblib"))
if not models:
    st.error("No trained model in models/. Run src.train first (see README).")
    st.stop()
model_path = st.sidebar.selectbox("Model", models, format_func=lambda p: p.name)
bundle = load_bundle(model_path)
th = bundle["thresholds"]
st.sidebar.caption(f"Type: {bundle['kind']} · review ≥ {th['review']:.2f} · high ≥ {th['high']:.2f}")


def mask_domain(d: str) -> str:
    if not d:
        return "(none)"
    head, _, tail = d.partition(".")
    return (head[:2] + "***." + tail) if tail else head[:2] + "***"


def show_one(rec: dict) -> None:
    s = float(score(bundle, pd.DataFrame([rec]))[0])
    decision = band(s, th)
    col1, col2 = st.columns([1, 2])
    col1.metric("Risk score", f"{s:.2f}")
    color = {"High priority review": "red", "Review": "orange", "Lower risk": "green"}[decision]
    col1.markdown(f"**Decision:** :{color}[{decision}]")
    col1.caption(f"Sender domain: {mask_domain(rec['sender_domain'])}")
    with col2:
        st.markdown(f"**Subject:** {rec['subject']}")
        cues = explain_metadata(rec)
        if cues:
            st.markdown("**Warning indicators**")
            for c in cues:
                st.markdown(f"- {c}")
        terms = top_terms(bundle, rec)
        if terms:
            st.markdown("**Words pushing the score up**")
            st.write(", ".join(t for t, _ in terms))
        st.caption("Indicators are hints, not proof of malicious intent.")


tab_paste, tab_file = st.tabs(["Paste one email", "Upload .eml or CSV batch"])

with tab_paste:
    with st.form("paste"):
        sender = st.text_input("From", "billing@summitsteel.example")
        reply_to = st.text_input("Reply-To (optional)", "")
        subject = st.text_input("Subject", "URGENT: updated bank details before today's payment")
        body = st.text_area("Body (plain text)", height=180)
        go = st.form_submit_button("Score")
    if go:
        show_one(build_record(0, subject, body, sender, reply_to or None))

with tab_file:
    up = st.file_uploader("File", type=["eml", "csv"])
    if up is not None:
        if up.size > MAX_UPLOAD_MB * 1_000_000:
            st.error(f"File larger than {MAX_UPLOAD_MB} MB was rejected.")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / Path(up.name).name.replace("..", "_")
                path.write_bytes(up.getvalue())
                if path.suffix.lower() == ".eml":
                    rec = parse_eml(path, label=0, source="upload")
                    if rec is None:
                        st.error("Message could not be parsed safely and was rejected.")
                    else:
                        show_one(rec)
                else:
                    try:
                        df = ingest_csv(path).head(MAX_BATCH)
                    except ValueError as e:
                        st.error(str(e))
                        st.stop()
                    df["score"] = score(bundle, df)
                    df["decision"] = [band(s, th) for s in df["score"]]
                    df["sender"] = df["sender_domain"].map(mask_domain)
                    st.dataframe(df.sort_values("score", ascending=False)[["score", "decision", "subject", "sender"]],
                                 use_container_width=True)
                    st.caption(f"Showing up to {MAX_BATCH} messages, highest risk first.")
