"""Tests for src.models."""

from src.models import logistic_model, random_forest_model, lightgbm_model


def test_models_are_pipelines():
    assert logistic_model().named_steps["model"] is not None
    assert random_forest_model().named_steps["model"] is not None
    assert lightgbm_model().named_steps["model"] is not None
