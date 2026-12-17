import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from resumematch.model import (  # noqa: E402
    CLASSIFIERS, load_dataset, match_score, predict_category, skill_gap, train_and_compare,
)
from resumematch.preprocess import clean_text  # noqa: E402
from resumematch.skills import extract_skills  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_resumes.csv"


def test_clean_text_removes_noise_and_stopwords():
    out = clean_text("Contact me at a@b.com or https://x.io. I am skilled in Python and C++!")
    assert "python" in out and "c++" in out
    assert "http" not in out and "@" not in out
    assert " and " not in f" {out} "


def test_extract_skills_handles_aliases():
    skills = extract_skills("Built apps with ReactJS, NodeJS and sklearn; used Git daily.")
    assert {"react", "node.js", "scikit-learn", "git"} <= skills


def test_single_letter_skills_not_matched_inside_words():
    assert "c" not in extract_skills("I like cricket and coding")
    assert "c" in extract_skills("Languages: C, Python")


def test_skill_gap():
    have, missing = skill_gap("Python, Flask and SQL developer", "Need Python, React.js and Node.js")
    assert have == ["python"]
    assert set(missing) == {"react", "node.js"}


def test_match_score_ranks_relevant_resume_higher():
    job = "Python developer with Flask, REST API and SQL experience"
    good = "Python developer. Built REST API services in Flask with SQL databases."
    bad = "Civil engineer experienced in AutoCAD and site supervision."
    assert match_score(good, job) > match_score(bad, job)
    assert 0 <= match_score(bad, job) <= 100


def test_training_compares_all_three_models():
    df = load_dataset(SAMPLE)
    result = train_and_compare(df)
    assert set(result.scores) == set(CLASSIFIERS)
    assert result.best_name in CLASSIFIERS
    assert all(0 <= s <= 1 for s in result.scores.values())
    category, top = predict_category(
        result.best_model, "Docker, Kubernetes, Jenkins CI/CD pipelines on AWS with Terraform"
    )
    assert category == "DevOps Engineer"
    assert len(top) == 3
