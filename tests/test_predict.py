"""Tests for src.predict."""

import json

from src.predict import predict


def test_fallback_for_empty_inputs():
    result = predict("", "")
    assert result["confidence"] <= 0.1
    assert result["explanation"]
    assert json.loads(json.dumps(result)) == result


def test_output_schema():
    result = predict("Python engineer", "Python job")
    assert set(result) == {
        "score", "suitability", "matched_skills", "missing_mandatory",
        "unknown_requirements", "experience_assessment",
        "qualification_assessment", "explanation", "confidence",
    }


def test_unknown_requirements_are_not_missing_mandatory():
    result = predict(
        "Analyst with five years of experience and Bachelor degree.",
        "Mandatory Python, SQL and machine learning. Three years experience.",
    )
    assert result["unknown_requirements"] or result["missing_mandatory"]
    if result["unknown_requirements"]:
        assert set(result["unknown_requirements"]).isdisjoint(result["missing_mandatory"])
