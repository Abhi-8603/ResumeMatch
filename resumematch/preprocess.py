"""Text cleaning for resumes: lowercase, strip noise, tokenize, remove stopwords, lemmatize.

Uses NLTK when its data is installed (run `python -m resumematch.setup_nltk` once).
If the data is missing, it falls back to a regex tokenizer and scikit-learn's stopword
list, so the app still runs.
"""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    _STOPWORDS = set(stopwords.words("english"))
    _LEMMATIZER = WordNetLemmatizer()
    _LEMMATIZER.lemmatize("tests")  # fails here if wordnet is missing
    word_tokenize("check punkt")  # fails here if punkt is missing
    NLTK_READY = True
except (ImportError, LookupError):
    _STOPWORDS = set(ENGLISH_STOP_WORDS)
    _LEMMATIZER = None
    NLTK_READY = False

_URL = re.compile(r"http\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+")
_NON_ALPHA = re.compile(r"[^a-z+#\s]")  # keep c++ and c#


def tokenize(text: str) -> list[str]:
    if NLTK_READY:
        return word_tokenize(text)
    return text.split()


def clean_text(text: str) -> str:
    """Return a cleaned, lemmatized string ready for TF-IDF."""
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _NON_ALPHA.sub(" ", text)
    tokens = [t for t in tokenize(text) if t not in _STOPWORDS and len(t) > 1]
    if _LEMMATIZER is not None:
        tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)
