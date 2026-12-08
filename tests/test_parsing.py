"""Tests for src.parsing."""

from src.parsing import extract_skills, requirement_states


def test_extract_skills():
    assert "python" in extract_skills("Python and SQL engineer")


def test_missing_requirement_is_unknown():
    met, unknown, contradicted = requirement_states(
        "Software engineer with a degree",
        "Mandatory: Python experience",
    )
    assert not met
    assert unknown


def test_explicit_contradiction_is_not_unknown():
    met, unknown, contradicted = requirement_states(
        "No experience with Python and I do not have SQL",
        "Mandatory Python and SQL",
    )
    assert not met
    assert contradicted
