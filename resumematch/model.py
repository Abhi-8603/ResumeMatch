"""Train, compare and save resume classifiers, and score resumes against job descriptions."""
from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .preprocess import clean_text
from .skills import extract_skills

CLASSIFIERS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Naive Bayes": lambda: MultinomialNB(),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
}


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", classifier),
    ])


def load_dataset(path):
    """Load a CSV with 'Category' and 'Resume' columns, drop duplicates and clean the text."""
    df = pd.read_csv(path)
    missing = {"Category", "Resume"} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    df = df.dropna(subset=["Category", "Resume"]).drop_duplicates(subset=["Resume"])
    df["clean"] = df["Resume"].map(clean_text)
    return df


@dataclass
class TrainResult:
    scores: dict
    best_name: str
    best_model: Pipeline
    report: str


def train_and_compare(df, test_size=0.2, random_state=42):
    """Train all three classifiers on the same split and keep the most accurate one."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["Category"], test_size=test_size,
        random_state=random_state, stratify=df["Category"],
    )
    scores, models = {}, {}
    for name, factory in CLASSIFIERS.items():
        model = make_pipeline(factory()).fit(X_train, y_train)
        scores[name] = accuracy_score(y_test, model.predict(X_test))
        models[name] = model
    best = max(scores, key=scores.get)
    report = classification_report(y_test, models[best].predict(X_test), zero_division=0)
    # Refit the winner on all data before saving
    final = make_pipeline(CLASSIFIERS[best]()).fit(df["clean"], df["Category"])
    return TrainResult(scores, best, final, report)


def save_model(model, path):
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)


def predict_category(model, resume_text):
    """Return the predicted category and the top-3 (category, probability) pairs."""
    clean = clean_text(resume_text)
    category = model.predict([clean])[0]
    top = []
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([clean])[0]
        classes = model.classes_
        top = sorted(zip(classes, probs), key=lambda p: p[1], reverse=True)[:3]
    return category, top


def match_score(resume_text, job_text):
    """Cosine similarity (0–100) between a resume and a job description using TF-IDF."""
    docs = [clean_text(resume_text), clean_text(job_text)]
    if not all(docs):
        return 0.0
    vectors = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(docs)
    return round(float(cosine_similarity(vectors[0], vectors[1])[0, 0]) * 100, 1)


def skill_gap(resume_text, job_text):
    """Skills the job asks for, split into those the resume has and those it is missing."""
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_text)
    return sorted(job_skills & resume_skills), sorted(job_skills - resume_skills)
