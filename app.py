import streamlit as st
import joblib
import re
import string

model = joblib.load('fake_news_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'^[^()]{0,60}\(reuters\)\s*-?\s*', '', text)
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

st.title("Fake News Detector")
news = st.text_area("Paste a full news article here:", height=250)

if st.button("Check"):
    if len(news.split()) < 30:
        st.warning("Please paste a longer article (at least a few sentences).")
    else:
        vec = vectorizer.transform([clean_text(news)])
        prob = model.predict_proba(vec)[0]
        if prob[1] > 0.5:
            st.success(f"Real News (confidence {prob[1]:.0%})")
        else:
            st.error(f"Fake News (confidence {prob[0]:.0%})")
        st.caption("Style-based prediction, not a fact check.")