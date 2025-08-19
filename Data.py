import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Ensure NLTK data is downloaded
nltk.download('wordnet', quiet=True)
nltk.download('vader_lexicon', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('omw-1.4', quiet=True)


# Initialize lemmatizer and stopwords
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
analyzer = SentimentIntensityAnalyzer()

# Define the improved_preprocess_v2 function
def improved_preprocess_v2(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|\d+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# Define the get_sentiment function
def get_sentiment(text):
    score = analyzer.polarity_scores(text)['compound']
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

# Define the email_pipeline function (will load model and vectorizer later in the Streamlit app)
def email_pipeline(email_text, model, vectorizer):
    clean = improved_preprocess_v2(email_text)
    vectorized = vectorizer.transform([clean])
    spam_pred_numeric = model.predict(vectorized)[0]

    spam_pred_label = "Spam" if spam_pred_numeric == 1 else "Ham"

    if spam_pred_label == "Ham":
        sentiment = get_sentiment(email_text)
    else:
        sentiment = "Not Applicable (Spam)"

    return {"Spam": spam_pred_label, "Sentiment": sentiment}

# Placeholder for loading model and vectorizer - this will be done in the Streamlit app script
# model = joblib.load("spam_model.pkl")
# vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Load the saved model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

print("Model and vectorizer loaded successfully.")

st.title("Email Spam and Sentiment Analyzer")

st.write("""
This application classifies email messages as either 'Spam' or 'Ham' (not spam).
For emails classified as 'Ham', it also provides a sentiment analysis (Positive, Negative, or Neutral).
""")

st.markdown("Paste your email text below:")

# Create a text area for user input
email_text = st.text_area("Enter email text:")

# The user's input is now stored in the `email_text` variable.
# In the next step, we will process this input if it's not empty.

# Check if the email_text variable is not empty
if email_text:
    # Call the email_pipeline function with the user's input, loaded model, and vectorizer
    result = email_pipeline(email_text, model, vectorizer)

    # Display the results
    st.subheader("Analysis Results:")
    st.write(f"**Spam Prediction:** {result['Spam']}")
    if result['Spam'] == "Ham":
        st.write(f"**Sentiment:** {result['Sentiment']}")
        if st.button("Copy Result"):
            st.write("Result copied! (You can manually copy from here.)")

    # Add a button to allow users to analyze another email
    if st.button("Analyze Another Email"):
        st.experimental_rerun()