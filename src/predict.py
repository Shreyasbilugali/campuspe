"""Public prediction API for resume-job suitability matching."""

import logging
import re
from pathlib import Path
from typing import Dict

from langdetect import LangDetectException, detect

from .models import load_model
from .parsing import extract_skills, requirement_states

LOGGER = logging.getLogger(__name__)


def predict(resume: str, job_description: str) -> Dict[str, object]:
    """Predict suitability and return a JSON-serializable assessment.

    Args:
        resume: Plain-text resume content.
        job_description: Plain-text job-description content.

    Returns:
        A JSON-serializable dictionary containing the exact public output schema.
    """
    if not isinstance(resume, str) or not isinstance(job_description, str):
        return _fallback("Resume and job description must be text.")
    resume = resume.strip()
    job_description = job_description.strip()
    if not resume or not job_description:
        return _fallback("Resume or job description is empty.")
    if len(resume) < 20 or len(job_description) < 20:
        return _fallback("Input is too short for a reliable assessment.")
    try:
        if detect(resume) != "en" or detect(job_description) != "en":
            return _fallback("At least one input is not recognized as English.")
    except LangDetectException:
        return _fallback("Input language could not be determined.")

    met, unknown, contradicted = requirement_states(resume, job_description)
    matched = extract_skills(resume)
    jd_skills = set(extract_skills(job_description))
    matched_skills = sorted(set(matched) & jd_skills)
    model_path = Path("models/suitability.joblib")

    score = 0
    label = "Unsuitable"
    confidence = 0.25
    if model_path.exists():
        try:
            model = load_model(str(model_path))
            row = {"resume": resume, "job_description": job_description}
            probabilities = model.predict_proba([row])[0]
            index = int(probabilities.argmax())
            label = str(model.classes_[index])
            confidence = round(float(probabilities[index]), 4)
            score = int(round(float(probabilities[index]) * 100))
        except Exception as exc:
            LOGGER.exception("Prediction failed: %s", exc)
            return _fallback("A trained model artifact could not be used.")
    else:
        return _fallback("No trained model is available.")

    experience_assessment = _experience_assessment(resume, job_description)
    qualification_assessment = _qualification_assessment(resume, job_description)
    explanation = (
        f"The model predicts {label} with {confidence:.1%} confidence. "
        f"{len(met)} requirements appear met, {len(unknown)} are unknown, and "
        f"{len(contradicted)} appear contradicted."
    )
    return {
        "score": max(0, min(100, score)),
        "suitability": label,
        "matched_skills": matched_skills,
        "missing_mandatory": contradicted,
        "unknown_requirements": unknown,
        "experience_assessment": experience_assessment,
        "qualification_assessment": qualification_assessment,
        "explanation": explanation,
        "confidence": float(confidence),
    }


def _experience_assessment(resume: str, job_description: str) -> dict[str, object]:
    resume_match = re.findall(r"\b(\d{1,2})\s*(?:\+?\s*)?(?:years?|yrs?)\b", resume.lower())
    jd_match = re.findall(r"\b(\d{1,2})\s*(?:\+?\s*)?(?:years?|yrs?)\b", job_description.lower())
    resume_years = max(map(int, resume_match), default=None)
    required_years = max(map(int, jd_match), default=None)
    if required_years is None:
        state = "UNKNOWN"
    elif resume_years is None:
        state = "UNKNOWN"
    elif resume_years >= required_years:
        state = "MET"
    else:
        state = "UNKNOWN"
    return {"state": state, "resume_years": resume_years, "required_years": required_years}


def _qualification_assessment(resume: str, job_description: str) -> dict[str, object]:
    degree_terms = ("bachelor", "master", "phd", "degree", "diploma")
    resume_degrees = [term for term in degree_terms if term in resume.lower()]
    required = [term for term in degree_terms if term in job_description.lower()]
    state = "MET" if required and any(term in resume_degrees for term in required) else "UNKNOWN"
    if required and not resume_degrees:
        state = "UNKNOWN"
    return {"state": state, "resume_qualifications": resume_degrees, "required_qualifications": required}


def _fallback(reason: str) -> Dict[str, object]:
    return {
        "score": 0,
        "suitability": "Unsuitable",
        "matched_skills": [],
        "missing_mandatory": [],
        "unknown_requirements": [],
        "experience_assessment": {"state": "UNKNOWN", "reason": reason},
        "qualification_assessment": {"state": "UNKNOWN", "reason": reason},
        "explanation": reason,
        "confidence": 0.1,
    }
