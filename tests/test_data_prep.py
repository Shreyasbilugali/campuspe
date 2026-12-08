"""Tests for src.data_prep."""

from src.data_prep import generate_dataset


def test_generate_dataset(tmp_path):
    path = tmp_path / "pairs.csv"
    result = generate_dataset(str(path), seed=42, per_role=3)
    assert path.exists()
    assert result == str(path)
