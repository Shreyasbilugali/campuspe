"""Tests for src.evaluate."""

from src.evaluate import evaluate_models


def test_evaluate_models_is_available():
    assert callable(evaluate_models)
