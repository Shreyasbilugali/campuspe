"""Generate a reproducible synthetic corpus of resume and job pairs."""

import csv
import random
from pathlib import Path

ROLES = [
    ("data analyst", ["python", "sql", "excel", "tableau", "statistics"], "Analyze datasets and present dashboards"),
    ("data scientist", ["python", "machine learning", "sql", "pandas", "statistics"], "Build predictive models"),
    ("ml engineer", ["python", "machine learning", "docker", "aws", "git"], "Deploy machine learning services"),
    ("software engineer", ["python", "git", "sql", "docker", "communication"], "Build reliable applications"),
    ("backend engineer", ["python", "django", "sql", "docker", "git"], "Develop backend APIs"),
    ("frontend engineer", ["javascript", "react", "git", "communication", "project management"], "Build responsive interfaces"),
    ("cloud engineer", ["aws", "docker", "kubernetes", "linux", "git"], "Operate cloud infrastructure"),
    ("devops engineer", ["docker", "kubernetes", "git", "aws", "project management"], "Automate delivery pipelines"),
    ("nlp engineer", ["python", "nlp", "pytorch", "machine learning", "git"], "Build language systems"),
    ("computer vision engineer", ["python", "computer vision", "tensorflow", "pytorch", "git"], "Build vision systems"),
    ("business analyst", ["excel", "sql", "communication", "project management", "power bi"], "Bridge technical teams and business"),
    ("project manager", ["project management", "leadership", "communication", "excel", "agile"], "Coordinate teams and delivery"),
]


def generate_dataset(output_path: str = "data/raw/synthetic_pairs.csv", seed: int = 42, per_role: int = 40) -> str:
    """Generate reproducible resume/JD pairs with role-level groups."""
    random.seed(seed)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for role_index, (role, mandatory, description) in enumerate(ROLES):
        for candidate_index in range(per_role):
            # Label quality is sampled independently and then noisy resume/JD
            # profiles are constructed around it; this avoids a direct label =
            # fixed overlap rule that would make the features trivially derive the label.
            label = random.choices(
                ["Suitable", "Partially Suitable", "Unsuitable"],
                weights=[0.34, 0.33, 0.33],
                k=1,
            )[0]
            common_skills = random.sample(mandatory, k=len(mandatory))
            unrelated = ["excel", "communication", "git", "leadership"]
            if label == "Suitable":
                resume_skills = common_skills
                years = random.randint(3, 10)
            elif label == "Partially Suitable":
                resume_skills = common_skills[:random.randint(2, max(2, len(mandatory) - 1))]
                resume_skills += random.sample(unrelated, k=random.randint(0, 2))
                years = random.randint(1, 7)
            else:
                resume_skills = random.sample(unrelated, k=random.randint(1, 3))
                years = random.randint(0, 6)
            resume = (
                f"{role.title()} with {years} years of experience. "
                f"Skills: {', '.join(resume_skills)}. "
                "Education: Bachelor degree in Computer Science."
            )
            jd = (
                f"Role: {role}. {description}. "
                f"Mandatory requirements: {', '.join(mandatory)}. "
                "Required: Bachelor degree and relevant experience."
            )
            rows.append({
                "id": f"{role_index}-{candidate_index}",
                "resume": resume,
                "job_description": jd,
                "label": label,
                "role": role,
            })
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "resume", "job_description", "label", "role"])
        writer.writeheader()
        writer.writerows(rows)
    return output_path
