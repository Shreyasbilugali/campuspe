"""Parse resume and job-description text into structured representations."""

import re

SKILL_PATTERNS = (
    "python", "sql", "machine learning", "deep learning", "statistics",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
    "data analysis", "data visualization", "tableau", "power bi",
    "excel", "git", "docker", "kubernetes", "aws", "azure", "gcp",
    "javascript", "java", "c++", "c#", "react", "node.js",
    "nlp", "computer vision", "spark", "airflow", "flask", "django",
    "communication", "leadership", "project management",
)


def extract_skills(text: str) -> list[str]:
    """Extract known skills using normalized text matching."""
    normalized = text.lower()
    found = set()
    for skill in SKILL_PATTERNS:
        if re.search(r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])", normalized):
            found.add(skill)
    return sorted(found)


def extract_requirements(job_description: str) -> list[str]:
    """Extract simple comma/line-oriented requirement phrases."""
    lines = re.split(r"[\n;]+", job_description)
    candidates: list[str] = []
    for line in lines:
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if cleaned:
            candidates.append(cleaned[:200])
    if len(candidates) == 1:
        candidates = [part.strip() for part in re.split(r",|\band\b", candidates[0]) if len(part.strip()) > 3]
    return candidates[:30]


def requirement_states(resume: str, job_description: str) -> tuple[list[str], list[str], list[str]]:
    """Classify job requirements as met, unknown, or contradicted."""
    resume_lower = resume.lower()
    resume_skills = set(extract_skills(resume))
    met: list[str] = []
    unknown: list[str] = []
    contradicted: list[str] = []
    contradiction_markers = ("no experience", "not familiar", "cannot", "do not have", "lack ")

    for requirement in extract_requirements(job_description):
        skills = set(extract_skills(requirement))
        phrase_lower = requirement.lower()
        if skills:
            conflict = False
            for skill in skills:
                skill_match = re.search(re.escape(skill), resume_lower)
                if skill_match:
                    context_start = max(0, skill_match.start() - 40)
                    context = resume_lower[context_start:skill_match.end() + 40]
                    if any(marker in context for marker in contradiction_markers):
                        conflict = True
                        break
            if conflict:
                contradicted.append(requirement)
            elif skills.issubset(resume_skills):
                met.append(requirement)
            else:
                # Absence is unknown, never a confirmed mismatch.
                unknown.append(requirement)
        elif re.search(r"\b(required|must|mandatory)\b", phrase_lower):
            unknown.append(requirement)
    return met, unknown, contradicted
