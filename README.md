# Natural Language Processing — Cyberbullying Detection

A machine learning system that detects and classifies cyberbullying from social media comments, built with Scikit-learn and Streamlit, developed as a final project for Natural Language Processing (Binus University, Semester 4).

## Features

- Text preprocessing pipeline: HTML unescaping, URL/mention/hashtag removal, tokenization, stopword removal, and POS-aware lemmatization
- TF-IDF vectorization with bigram support (`ngram_range=(1,2)`)
- Multi-model training & comparison: Logistic Regression, Naive Bayes, SVM, Random Forest, and Decision Tree
- Confusion matrix and accuracy bar chart visualization for all models
- Interactive Streamlit web app for real-time comment analysis with confidence scores

## Dataset

- **Source:** [Cyberbullying Classification — Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)
- **Size:** ~47,692 tweets (47,656 after deduplication)
- **Labels:** `religion`, `age`, `gender`, `ethnicity`, `not_cyberbullying`, `other_cyberbullying`

## Files

| File / Folder | Description |
|---------------|-------------|
| `Logistic.ipynb` | Main notebook — preprocessing, TF-IDF, training all 5 models, and evaluation |
| `app.py` | Streamlit web app for real-time cyberbullying detection |
| `requirements.txt` | Python dependencies |
| `Dataset/` | Contains the raw CSV dataset |
| `Model/` | Stores trained model `.pkl` files and the TF-IDF vectorizer |

## Requirements

```
streamlit
pandas
scikit-learn
nltk
```

Install with:

```bash
pip install -r requirements.txt
```

Then download the required NLTK data (runs automatically on first `app.py` launch, or run manually):

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
```

## Usage

### 1. Train the models

Open and run all cells in `Logistic.ipynb`. This will:

- Preprocess the dataset
- Vectorize text using TF-IDF
- Train all 5 models and save them to the `Model/` folder
- Display confusion matrices and an accuracy comparison chart

### 2. Run the web app

```bash
streamlit run app.py
```

- Enter any social media comment in the text box
- Click **Analyze Comment**
- The app will display the predicted cyberbullying category, confidence level, and probability scores for all classes

## Models

| Model | Description |
|-------|-------------|
| Logistic Regression | Primary model used in the web app |
| Naive Bayes | Multinomial NB baseline |
| SVM | LinearSVC wrapped with CalibratedClassifierCV |
| Random Forest | 100 estimators, parallel training |
| Decision Tree | Single tree, interpretable baseline |

## Notes

- `Model/*.pkl` files are excluded from the repository. Run `Logistic.ipynb` first to generate them locally before launching `app.py`.
- The `Dataset/` folder must contain `cyberbullying_tweets.csv` before running the notebook.
