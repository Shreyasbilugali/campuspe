"""Compare local classifiers with group-aware cross-validation."""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import label_binarize

from .models import (
    lightgbm_model,
    logistic_model,
    random_forest_model,
    save_model,
    tfidf_baseline,
)

LOGGER = logging.getLogger(__name__)


def evaluate_models(data_path: str, model_path: str) -> dict[str, Any]:
    """Group-aware evaluation of three local approaches and one TF-IDF-style baseline."""
    frame = pd.read_csv(data_path)
    rows = [
        {"resume": str(r.resume), "job_description": str(r.job_description)}
        for r in frame.itertuples(index=False)
    ]
    y = frame["label"].astype(str).to_numpy()
    groups = frame["role"].astype(str).to_numpy()
    classes = sorted(set(y))
    folds = GroupKFold(n_splits=min(5, frame["role"].nunique()))

    reports: dict[str, dict[str, Any]] = {}
    all_models = {
        "tfidf_cosine_logistic_baseline": logistic_model(),
        "tfidf_cosine_baseline": tfidf_baseline(),
        "random_forest": random_forest_model(),
        "lightgbm": lightgbm_model(),
    }
    best_name = ""
    best_macro_f1 = -1.0
    best_model = None

    for name, factory in all_models.items():
        predictions = []
        truths = []
        probabilities = []
        for train_idx, test_idx in folds.split(rows, y, groups):
            model = type(factory).from_name if False else _clone(factory)
            train_rows = [rows[i] for i in train_idx]
            test_rows = [rows[i] for i in test_idx]
            model.fit(train_rows, y[train_idx])
            pred = model.predict(test_rows)
            predictions.extend(pred.tolist())
            truths.extend(y[test_idx].tolist())
            if hasattr(model, "predict_proba"):
                probabilities.extend(model.predict_proba(test_rows).tolist())

        report = classification_report(truths, predictions, output_dict=True, zero_division=0)
        macro_f1 = float(f1_score(truths, predictions, average="macro"))
        auc = None
        if probabilities:
            try:
                binary = label_binarize(truths, classes=classes)
                auc = float(roc_auc_score(binary, probabilities, multi_class="ovr"))
                brier = float(sum(
                    brier_score_loss(binary[:, i], [p[i] for p in probabilities])
                    for i in range(len(classes))
                ) / len(classes))
                fraction_positive, mean_predicted = calibration_curve(
                    binary.ravel(), [
                        probability
                        for row in probabilities
                        for probability in row
                    ], n_bins=10, strategy="uniform"
                )
            except ValueError:
                auc = None
                brier = None
                fraction_positive = None
                mean_predicted = None
        reports[name] = {
            "precision_recall_f1_macro": report["macro avg"],
            "per_class": {c: report[c] for c in classes if c in report},
            "confusion_matrix": confusion_matrix(truths, predictions, labels=classes).tolist(),
            "classes": classes,
            "roc_auc_ovr": auc,
            "mean_brier_score": brier if probabilities else None,
            "calibration": {
                "fraction_positive": (
                    fraction_positive.tolist() if fraction_positive is not None else None
                ),
                "mean_predicted_value": (
                    mean_predicted.tolist() if mean_predicted is not None else None
                ),
            },
            "macro_f1": macro_f1,
        }
        LOGGER.info("Model %s macro-F1: %.4f", name, macro_f1)
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_name = name
            best_model = _clone(factory)

    best_model.fit(rows, y)
    saved = save_model(best_model, model_path)
    result = {
        "selected_model": best_name,
        "model_path": saved,
        "classes": classes,
        "random_seed": 42,
        "split": "GroupKFold by role",
        "reports": reports,
    }
    output = Path("experiments/latest_metrics.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    LOGGER.info("Selected model %s and saved to %s", best_name, saved)
    return result


def _clone(model: Any) -> Any:
    """Clone a pipeline so folds cannot share fitted preprocessing state."""
    from sklearn.base import clone
    return clone(model)
