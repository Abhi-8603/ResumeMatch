# ResumeMatch – Resume Screening Using Machine Learning

Upload a resume and a job description to get a **predicted job category**, a **match score** and a list of **missing skills**.

Built with **Python, Pandas, Scikit-learn, NLTK and Streamlit**.

## How it works
1. **Preprocessing** (`resumematch/preprocess.py`): lowercasing, removing URLs, emails and symbols, tokenization, stopword removal and lemmatization with NLTK.
2. **Features:** TF-IDF on unigrams and bigrams.
3. **Classification** (`resumematch/model.py`): Logistic Regression, Naive Bayes and Random Forest are trained on the same split and compared on accuracy. The best one is saved.
4. **Matching:** cosine similarity between the TF-IDF vectors of the resume and the job description gives a 0–100 match score.
5. **Skill gap** (`resumematch/skills.py`): a skills dictionary (with aliases such as ReactJS → react) finds the skills the job asks for that the resume does not mention.

## Dataset
Training uses the public **Resume Dataset** on Kaggle (`UpdatedResumeDataSet.csv`, columns `Category` and `Resume`, 25 job categories):
https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset

Download it and place it at `data/UpdatedResumeDataSet.csv`. `train.py` uses it automatically.

`data/sample_resumes.csv` is a small **synthetic** dataset (made by `scripts/make_sample_data.py`) so the app and tests run without downloading anything. Its accuracy numbers are not meaningful; use the Kaggle dataset for real results.

## Run locally
```bash
pip install -r requirements.txt
python -m resumematch.setup_nltk      # one-time NLTK data download
python train.py                        # trains and compares the 3 models, saves the best
streamlit run app.py
```

## Run the tests
```bash
pytest
```

## Project structure
```
app.py                   Streamlit web app
train.py                 trains, compares and saves the classifiers
resumematch/preprocess.py  text cleaning with NLTK
resumematch/model.py       TF-IDF pipelines, training, prediction, match score, skill gap
resumematch/skills.py      skills dictionary and extraction
scripts/make_sample_data.py  builds the synthetic sample dataset
tests/                   pytest tests
```
