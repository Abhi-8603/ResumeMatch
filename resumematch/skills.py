"""A dictionary of common skills, used to find which skills a job asks for that a resume lacks."""
import re

SKILLS = {
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#", "c", "go", "rust", "kotlin",
    "swift", "php", "ruby", "r", "matlab", "scala", "sql", "bash",
    # Web
    "html", "css", "react", "react.js", "angular", "vue", "node.js", "express", "django",
    "flask", "fastapi", "spring boot", "rest api", "graphql", "next.js", "tailwind",
    # Data and ML
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras", "nltk", "spacy",
    "machine learning", "deep learning", "nlp", "computer vision", "data analysis",
    "data visualization", "statistics", "power bi", "tableau", "excel", "streamlit",
    # Databases
    "mysql", "postgresql", "mongodb", "sqlite", "redis", "oracle",
    # DevOps and cloud
    "git", "github", "docker", "kubernetes", "aws", "azure", "gcp", "linux", "ci/cd", "jenkins",
    # Testing and practice
    "pytest", "junit", "selenium", "unit testing", "agile", "scrum", "jira",
    # Civil engineering
    "autocad", "staad.pro", "etabs", "revit", "primavera", "ms project", "quantity surveying",
    "estimation", "boq", "structural analysis", "surveying",
}

# Different spellings that mean the same skill
ALIASES = {
    "reactjs": "react", "react.js": "react", "nodejs": "node.js", "node": "node.js",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "postgres": "postgresql",
    "restful": "rest api", "rest apis": "rest api", "ml": "machine learning",
    "staad pro": "staad.pro", "k8s": "kubernetes", "js": "javascript",
}

_SINGLE_LETTER = {"c", "r"}  # only count these when written as a standalone word


def _pattern(term):
    escaped = re.escape(term)
    return re.compile(rf"(?<![\w+#.]){escaped}(?![\w+#])", re.IGNORECASE)


_TERMS = {term: _pattern(term) for term in SKILLS | set(ALIASES)}


def extract_skills(text: str) -> set[str]:
    """Return the canonical names of the skills mentioned in the text."""
    found = set()
    for term, pattern in _TERMS.items():
        if term in _SINGLE_LETTER:
            if re.search(rf"(?:^|[\s,;(|]){term}(?:$|[\s,;)|])", text, re.IGNORECASE):
                found.add(term)
            continue
        if pattern.search(text):
            found.add(ALIASES.get(term, term))
    return found
