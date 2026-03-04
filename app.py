import pickle
import streamlit as st
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from string import punctuation

# ==============================
# Load trained model & vectorizer
# ==============================
with open("fake.pkl", "rb") as file:
    data = pickle.load(file)

model = data["model"]
vectorizer = data["vectorizer"]

# ==============================
# NLP Preprocessing
# ==============================
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    # lowercase
    text = text.lower()
    
    # remove punctuation & numbers
    text = re.sub(r'[^a-z\s]', '', text)
    
    # tokenize + stopword removal + lemmatization
    tokens = [
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words
    ]
    
    return " ".join(tokens)

# ==============================
# Streamlit UI
# ==============================
st.set_page_config(page_title="Fake News Detection", layout="centered")

st.title("📰 Fake News Detection Web Application")
st.write("Enter a news article or headline to check whether it is **FAKE** or **REAL**.")

news_input = st.text_area("📝 Enter News Text Here", height=200)

check_button = st.button("Check News")

# ==============================
# Prediction
# ==============================
if check_button:
    if news_input.strip() == "":
        st.error("⚠️ Please enter some news text first.")
    else:
        clean_text = preprocess(news_input)
        vector = vectorizer.transform([clean_text])
        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.error("🚨 This news is **FAKE**")
        else:
            st.success("✅ This news is **REAL**")


