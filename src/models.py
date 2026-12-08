"""Define and serialize local suitability prediction models."""

import joblib
from pathlib import Path
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler, Normalizer
from lightgbm import LGBMClassifier

from .features import ResumeJobTransformer


def tfidf_baseline() -> Pipeline:
    """Create a TF-IDF nearest-centroid cosine similarity baseline."""
    return Pipeline([
        ("features", ResumeJobTransformer()),
        ("normalize", Normalizer(norm="l2")),
        ("model", NearestCentroid(metric="euclidean")),
    ])


def logistic_model() -> Pipeline:
    """Create a mult-class logistic model using leakage-safe derived features."""
    return Pipeline([
        ("features", ResumeJobTransformer()),
        ("model", LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        )),
    ])


def random_forest_model() -> Pipeline:
    """Create a random-forest comparison model."""
    return Pipeline([
        ("features", ResumeJobTransformer()),
        ("model", RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1
        )),
    ])


def lightgbm_model() -> Pipeline:
    """Create a gradient-boosting comparison model."""
    return Pipeline([
        ("features", ResumeJobTransformer()),
        ("model", LGBMClassifier(
            n_estimators=200, random_state=42, class_weight="balanced",
            verbosity=-1, n_jobs=-1
        )),
    ])


def save_model(model: Any, path: str) -> str:
    """Save a trained model artifact and return its path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
    return str(destination)


def load_model(path: str) -> Any:
    """Load a trained model artifact."""
    return joblib.load(path)
