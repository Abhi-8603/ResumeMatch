"""Download the NLTK data this project needs. Run once: python -m resumematch.setup_nltk"""
import nltk

for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)
print("NLTK data ready.")
