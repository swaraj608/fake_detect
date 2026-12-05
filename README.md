# Fake News Detection

A machine learning project that classifies English news articles as **Real** or **Fake**, using TF-IDF text features and Logistic Regression. The trained model is served through a Streamlit web app.

**Live demo:** https://fakedetect-jbftpgappunoxrojn88mcpd.streamlit.app

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
3. [How It Works](#how-it-works)
4. [Project Structure](#project-structure)
5. [Installation and Usage](#installation-and-usage)
6. [Results](#results)
7. [Limitations](#limitations)
8. [Future Improvements](#future-improvements)
9. [Tech Stack](#tech-stack)

---

## Overview

Fake news spreads quickly, and checking every article by hand is not possible. This project trains a text classifier that learns the writing patterns of reliable news and unreliable news, then predicts the label of a new article.

Important: the model judges **writing style and word usage**. It does **not** verify facts. A well-written false article can be marked Real, and an unusual real article can be marked Fake.

## Dataset

- **Name:** Fake and Real News Dataset (ISOT), available on Kaggle.
- **Files:** `Fake.csv` and `True.csv`.
- **Size:** about 44,000 articles (roughly 21,000 real and 23,000 fake).
- **Language:** English.
- **Period and topics:** mostly US political and world news from about 2016 to 2017.
- **Real articles:** collected from Reuters.
- **Fake articles:** collected from websites flagged as unreliable.
- **Columns:** `title`, `text`, `subject`, `date`.

The CSV files are **not included** in this repository because of their size. Download them from Kaggle and place them in the same folder as the notebook.

## How It Works

1. **Load data:** read `Fake.csv` and `True.csv` with pandas.
2. **Label:** Fake = 0, Real = 1.
3. **Merge and shuffle:** combine both files and shuffle the rows.
4. **Clean text:** lowercase, remove the "(Reuters)" dateline, links, HTML tags, brackets, punctuation, and words containing numbers, then fix extra spaces.
5. **Split:** 75% training and 25% testing, stratified so both sets keep the same Fake/Real ratio.
6. **Vectorize:** TF-IDF with English stop words removed and up to 50,000 features.
7. **Train:** Logistic Regression (main model) and Decision Tree (for comparison).
8. **Evaluate:** accuracy, classification report, and confusion matrix on the unseen test set.
9. **Save:** the model and vectorizer are saved with `joblib` and loaded by the web app.

**Why the "(Reuters)" dateline is removed:** almost every real article starts with a line such as "WASHINGTON (Reuters) -". A model can reach very high accuracy by learning only that tag, without understanding the text. Removing it gives a more honest result.

## Project Structure

```
fake_detect/
├── fake.ipynb               # data loading, cleaning, training, evaluation
├── app.py                   # Streamlit web app
├── requirements.txt         # libraries needed by the app
├── fake_news_model.pkl      # trained Logistic Regression model
├── tfidf_vectorizer.pkl     # fitted TF-IDF vectorizer
├── .gitignore               # excludes the large CSV files
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
```

### 2. Install the libraries

```bash
pip install -r requirements.txt
```

To run the notebook as well, also install:

```bash
pip install pandas seaborn matplotlib jupyter
```

### 3. Run the web app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. Paste a **full article** (at least several sentences) and click **Check**.

### 4. (Optional) Retrain the model

1. Download `Fake.csv` and `True.csv` from Kaggle and place them next to `fake.ipynb`.
2. Open `fake.ipynb` in VS Code or Jupyter.
3. Run all cells in order. The last cell saves the new `.pkl` files.

Note: the `.pkl` files were created with **scikit-learn 1.7.2**. Use the same version, or retrain, to avoid loading errors.

## Results

| Model               | Accuracy        |
|---------------------|-----------------|
| Logistic Regression | _add your number_ |
| Decision Tree       | _add your number_ |

Copy these numbers from the evaluation cell of the notebook. Add the confusion matrix image if you like.

## Limitations

- **Narrow training data:** US political news from about 2016 to 2017. Results on other topics (sports, science, entertainment, health), other countries (including Indian news), or recent events can be unreliable.
- **Style, not facts:** the model cannot check whether a claim is true.
- **Short text:** one-line inputs give weak, near-guess results. Use full articles.
- **English only.**
- **Dataset bias:** real articles come from one agency (Reuters) and fake ones from certain websites, so the model may partly learn the source's style rather than truthfulness.

Treat the output as a "looks like" signal, not a final verdict.

## Future Improvements

- Train on newer and more varied datasets, including Indian and multi-topic news.
- Compare more models (Passive Aggressive Classifier, Random Forest, SVM).
- Try deep learning and transformer models (for example BERT).
- Show which words pushed a prediction toward Real or Fake.
- Add support for other languages.

## Tech Stack

- Python 3.12
- pandas, NumPy
- scikit-learn
- seaborn, matplotlib
- joblib
- Streamlit

## Author

Your Name  
GitHub: https://github.com/YOUR-USERNAME
