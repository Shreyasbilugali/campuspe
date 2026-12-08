"""Streamlit interface for the resume-job matcher."""

from io import BytesIO

import streamlit as st
from PyPDF2 import PdfReader

from src.predict import predict


st.set_page_config(page_title="Resume-Job Matcher", layout="wide")
st.title("Resume-Job Matcher")
st.caption("A local prototype for exploring how resume experience relates to a job description.")

st.subheader("Your documents")
resume_source = st.radio(
    "Resume format",
    options=["Upload PDF", "Enter text"],
    horizontal=True,
)

resume_text = ""
if resume_source == "Upload PDF":
    resume_file = st.file_uploader("Upload resume", type=["pdf"])
    if resume_file is not None:
        try:
            reader = PdfReader(BytesIO(resume_file.read()))
            resume_text = "\n".join(page.extract_text() or "" for page in reader.pages)
            if not resume_text.strip():
                st.warning("No selectable text was found. Try a text-based PDF or paste the resume.")
        except Exception as exc:
            st.error(f"Could not read PDF: {exc}")
else:
    resume_text = st.text_area("Resume text", height=260, placeholder="Paste the resume here")

job_description = st.text_area(
    "Job description",
    height=260,
    placeholder="Paste the complete job description here",
)

if st.button("Assess match", type="primary"):
    result = predict(resume_text, job_description)
    st.divider()
    st.subheader("Assessment")

    score_col, suitability_col, confidence_col = st.columns(3)
    score_col.metric("Score", result["score"], help="Model confidence for the predicted class, scaled to 0–100.")
    suitability_col.metric("Suitability", result["suitability"])
    confidence_col.metric("Confidence", f"{result['confidence']:.1%}")
    st.caption(result["explanation"])

    matched_col, missing_col, unknown_col = st.columns(3)
    matched_col.markdown("**Matched skills**")
    matched_col.write(result["matched_skills"] or "No listed skills matched.")
    missing_col.markdown("**Confirmed conflicts**")
    missing_col.write(result["missing_mandatory"] or "None identified.")
    unknown_col.markdown("**Unknown requirements**")
    unknown_col.write(result["unknown_requirements"] or "None identified.")

    experience_col, qualification_col = st.columns(2)
    experience_col.markdown("**Experience**")
    experience_col.json(result["experience_assessment"])
    qualification_col.markdown("**Qualifications**")
    qualification_col.json(result["qualification_assessment"])
