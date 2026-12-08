"""Retrain and evaluate all models with one reproducible command."""

import argparse
import logging
from pathlib import Path

from src.data_prep import generate_dataset
from src.evaluate import evaluate_models
from src.models import save_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain the resume-job suitability matcher")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-role", type=int, default=40)
    parser.add_argument("--data", default="data/raw/synthetic_pairs.csv")
    parser.add_argument("--model", default="models/suitability.joblib")
    args = parser.parse_args()

    generate_dataset(args.data, seed=args.seed, per_role=args.per_role)
    result = evaluate_models(args.data, args.model)
    LOGGER.info("Retraining complete: %s", result)


if __name__ == "__main__":
    main()
