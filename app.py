import streamlit as st
import joblib
import re
import file2
from transformers import pipeline

model = joblib.load("sentiment_svm_model.pkl")
vectorizer = joblib.load("sentiment_tfidf_vectorizer.pkl")

@st.cache_resource
def load_emotion_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base"
    )

emotion_model = load_emotion_model()

def clean_text(text):
    text = str(text)
    text = text.lower()

    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'<.*?>', ' ', text)

    text = re.sub(
        r'[^\w\s\u0900-\u097F'
        r'\U0001F000-\U0001FAFF'
        r'\u2600-\u27BF'
        r'!?.,:;\'"()\-]',
        ' ',
        text,
        flags=re.UNICODE
    )

    text = re.sub(r'\s+', ' ', text).strip()

    return text


def predict_sentiment(review):
    cleaned_text = clean_text(review)

    vectorized_text = vectorizer.transform([cleaned_text])

    prediction = model.predict(vectorized_text)[0]

    return prediction


def predict_emotion(text):
    result = emotion_model(text, top_k=1)[0]
    emotion = result["label"]
    confidence = result["score"]
    return emotion, confidence

st.set_page_config(
    page_title="Human State of Mind Analyzer",
    page_icon="😊",
    layout="centered"
)

st.title("😊 Human State of Mind Analyzer")

st.write(
    "Analyze the sentiment of e-commerce customer reviews."
)

st.write(
    "Supports English, and emoji-based reviews."
)

review = st.text_area(
    "Enter Customer Review",
    height=150,
    placeholder="Example: This product is very good 👍😊"
)

if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a customer review.")

    else:
        sentiment = predict_sentiment(review)

        st.subheader("Sentiment Result")

        emotion, confidence = predict_emotion(review)

        st.subheader("😊 Emotion Detection Result")

        emotion_names = {
            "joy": "Happy 😊",
            "sadness": "Sad 😢",
            "anger": "Angry 😡",
            "fear": "Fear 😨",
            "surprise": "Surprise 😲",
            "disgust": "Disgust 🤢",
            "neutral": "Neutral 😐"
        }

        st.success(emotion_names.get(emotion.lower(), emotion.title()))

        st.write("Confidence:", round(confidence * 100, 2), "%")
        
        if sentiment == "Positive":
            st.success("😊 Positive")

        elif sentiment == "Negative":
            st.error("😞 Negative")

        else:
            st.warning("😐 Neutral")

        st.subheader("Emotion Analysis")

        st.write("Detected Emotion:",emotion.capitalize())

        st.write("Confidence:", f"{confidence * 100:.2f}%")