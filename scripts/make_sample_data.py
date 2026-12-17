"""Generate data/sample_resumes.csv: a small SYNTHETIC dataset for demos and tests.

These resumes are made up from category word lists. Use the public Kaggle dataset
(see README) for real training and accuracy numbers.
"""
import csv
import random
from pathlib import Path

random.seed(7)

CATEGORIES = {
    "Data Science": ["python", "pandas", "numpy", "scikit-learn", "machine learning", "statistics",
                     "regression", "classification", "data visualization", "tensorflow", "nlp", "sql"],
    "Web Designing": ["html", "css", "javascript", "react", "bootstrap", "figma", "responsive design",
                      "ui", "ux", "wireframes", "photoshop", "tailwind"],
    "Java Developer": ["java", "spring boot", "hibernate", "microservices", "maven", "junit",
                       "rest api", "jsp", "servlets", "mysql", "oop", "jenkins"],
    "Python Developer": ["python", "django", "flask", "fastapi", "rest api", "postgresql", "celery",
                         "pytest", "docker", "git", "orm", "linux"],
    "DevOps Engineer": ["docker", "kubernetes", "aws", "jenkins", "ci/cd", "terraform", "ansible",
                        "linux", "bash", "monitoring", "prometheus", "git"],
    "Testing": ["selenium", "manual testing", "test cases", "regression testing", "jira", "bug tracking",
                "automation", "testng", "api testing", "postman", "agile", "qa"],
    "Civil Engineer": ["autocad", "staad.pro", "site supervision", "quantity surveying", "boq",
                       "structural analysis", "rcc design", "estimation", "surveying", "concrete",
                       "is 456", "construction"],
    "HR": ["recruitment", "onboarding", "payroll", "employee engagement", "hr policies", "interviewing",
           "talent acquisition", "performance appraisal", "training", "compliance", "hrms", "communication"],
}

TEMPLATES = [
    "Experienced professional skilled in {a}, {b} and {c}. Worked on projects involving {d} and {e}.",
    "Key skills: {a}, {b}, {c}, {d}. Responsible for {e} and {f} in a team environment.",
    "Completed internship using {a} and {b}. Built solutions with {c}, {d} and {e}. Familiar with {f}.",
    "Profile: hands-on with {a}, {b}, {c}. Education: B.Tech. Projects: {d}, {e}, {f}.",
]


def make_resume(words):
    picks = random.sample(words, 6)
    text = random.choice(TEMPLATES).format(**dict(zip("abcdef", picks)))
    return text + " " + " ".join(random.sample(words, 4))


def main(per_category=15):
    out = Path(__file__).resolve().parent.parent / "data" / "sample_resumes.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Category", "Resume"])
        for category, words in CATEGORIES.items():
            for _ in range(per_category):
                writer.writerow([category, make_resume(words)])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
