"""Run online/public-source smoke tests without modifying training data."""

import json
import urllib.request

from src.predict import predict


def main() -> None:
    resume_url = "https://raw.githubusercontent.com/jsonresume/resume-schema/master/sample.resume.json"
    resume_obj = json.loads(urllib.request.urlopen(resume_url, timeout=20).read())
    resume_parts = [resume_obj.get("basics", {}).get("summary", "")]
    for work in resume_obj.get("work", []):
        resume_parts.extend([
            work.get("position", ""),
            work.get("summary", ""),
            *work.get("highlights", []),
        ])
    for education in resume_obj.get("education", []):
        resume_parts.extend([
            education.get("studyType", ""),
            education.get("area", ""),
            *education.get("courses", []),
        ])
    for skill in resume_obj.get("skills", []):
        resume_parts.extend([skill.get("name", "")] + skill.get("keywords", []))
    resume = " ".join(str(part) for part in resume_parts if part)

    roles = [
        ("Data Scientist", (
            "Data Scientist role. Develop and implement analytics applications to transform data "
            "using Python, SQL, statistics and machine learning. Bachelor degree and 3 years experience required."
        )),
        ("Software Engineer", (
            "Software Engineer role. Build and maintain applications using JavaScript, Python, Java, "
            "Git, SQL and Docker. Bachelor degree and 3 years experience required."
        )),
        ("Project Manager", (
            "Project Manager role. Lead delivery and coordinate teams using project management, "
            "leadership, communication and Excel. Bachelor degree and 5 years experience required."
        )),
    ]
    report = []
    for role, job_description in roles:
        prediction = predict(resume, job_description)
        prediction["role"] = role
        prediction["resume_source"] = resume_url
        prediction["jd_source"] = "Test fixture written for this smoke test"
        report.append(prediction)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
