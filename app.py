"""ResumeMatch Streamlit app: upload a resume, compare it with a job description.

Run: streamlit run app.py
"""
from pathlib import Path

import streamlit as st
from pypdf import PdfReader

from resumematch.model import load_model, match_score, predict_category, skill_gap

MODEL_PATH = Path("models/resume_classifier.joblib")

st.set_page_config(page_title="ResumeMatch", page_icon="📄", layout="wide")


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH) if MODEL_PATH.exists() else None


def read_resume(uploaded) -> str:
    if uploaded.name.lower().endswith(".pdf"):
        return "\n".join(page.extract_text() or "" for page in PdfReader(uploaded).pages)
    return uploaded.read().decode("utf-8", errors="ignore")


st.title("📄 ResumeMatch")
st.caption("Resume screening with TF-IDF, cosine similarity and a trained job-category classifier")

model = get_model()
if model is None:
    st.warning("No trained model found. Run `python train.py` first, then reload this page.")

left, right = st.columns(2)
with left:
    uploaded = st.file_uploader("Upload a resume (PDF or TXT)", type=["pdf", "txt"])
    pasted = st.text_area("…or paste resume text", height=200)
with right:
    job = st.text_area("Paste the job description", height=290)

resume_text = read_resume(uploaded) if uploaded else pasted

if st.button("Analyse", type="primary", disabled=not resume_text.strip()):
    if model is not None:
        category, top = predict_category(model, resume_text)
        st.subheader(f"Predicted category: {category}")
        if top:
            st.write(" · ".join(f"{c} ({p:.0%})" for c, p in top))

    if job.strip():
        score = match_score(resume_text, job)
        have, missing = skill_gap(resume_text, job)

        st.subheader("Match with the job description")
        st.metric("Match score", f"{score}%")
        st.progress(min(score / 100, 1.0))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**✅ Skills you have**")
            st.write(", ".join(have) if have else "None of the listed skills found.")
        with c2:
            st.markdown("**❌ Missing skills**")
            st.write(", ".join(missing) if missing else "None – you cover every listed skill.")
    else:
        st.info("Paste a job description to see the match score and missing skills.")
