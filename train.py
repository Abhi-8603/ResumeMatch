"""Train the three classifiers, print their accuracy, and save the best one.

Usage:
    python train.py                              # uses data/UpdatedResumeDataSet.csv if present
    python train.py --data data/sample_resumes.csv
"""
import argparse
from pathlib import Path

from resumematch.model import load_dataset, save_model, train_and_compare
from resumematch.preprocess import NLTK_READY

FULL_DATASET = Path("data/UpdatedResumeDataSet.csv")
SAMPLE_DATASET = Path("data/sample_resumes.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=FULL_DATASET if FULL_DATASET.exists() else SAMPLE_DATASET)
    parser.add_argument("--out", type=Path, default=Path("models/resume_classifier.joblib"))
    args = parser.parse_args()

    if not NLTK_READY:
        print("Note: NLTK data not found, using the basic tokenizer. Run: python -m resumematch.setup_nltk")

    df = load_dataset(args.data)
    print(f"Loaded {len(df)} unique resumes in {df['Category'].nunique()} categories from {args.data}")

    result = train_and_compare(df)
    print("\nTest accuracy:")
    for name, acc in sorted(result.scores.items(), key=lambda s: s[1], reverse=True):
        print(f"  {name:<20} {acc:.1%}")
    print(f"\nBest model: {result.best_name}\n")
    print(result.report)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_model(result.best_model, args.out)
    print(f"Saved {result.best_name} to {args.out}")


if __name__ == "__main__":
    main()
