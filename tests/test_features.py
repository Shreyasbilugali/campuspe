"""Tests for src.features."""

from src.features import ResumeJobTransformer


def test_feature_transformer_fit_transform():
    rows = [{"resume": "Python SQL analyst", "job_description": "Python SQL required"}]
    transformer = ResumeJobTransformer()
    matrix = transformer.fit(rows).transform(rows)
    assert matrix.shape[0] == 1
