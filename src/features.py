"""Create TF-IDF, overlap, and structured features for the model."""

import re
from dataclasses import dataclass

from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

from .parsing import extract_skills


@dataclass
class ResumeJobFeatures:
    resume_text: str
    job_text: str


class ResumeJobTransformer(BaseEstimator, TransformerMixin):
    """Fit TF-IDF and textual/skill features only on training samples."""

    def fit(self, rows, y=None):
        texts = [f"{r['resume']} {r['job_description']}" for r in rows]
        self.resume_vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
        self.resume_vectorizer.fit(texts)
        return self

    def transform(self, rows):
        texts = [f"{r['resume']} {r['job_description']}" for r in rows]
        matrix = self.resume_vectorizer.transform(texts)
        extra = sparse.csr_matrix([[
            len(set(extract_skills(r["resume"])) & set(extract_skills(r["job_description"]))),
            len(set(extract_skills(r["resume"]))),
            len(set(extract_skills(r["job_description"]))),
            self._years(r["resume"]),
        ] for r in rows], dtype=float)
        return sparse.hstack([matrix, extra], format="csr")

    @staticmethod
    def _years(text: str) -> float:
        matches = re.findall(r"\b(\d{1,2})\s*(?:\+?\s*)?(?:years?|yrs?)\b", text.lower())
        return float(max(map(int, matches), default=0))
