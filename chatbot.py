import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("data/qa_dataset (1).csv")
df["clean_question"] = df["question"].str.lower()

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text

# TF-IDF model
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["clean_question"])

# Chatbot function
def get_answer(user_question):
    cleaned = clean_text(user_question)
    user_vec = vectorizer.transform([cleaned])
    similarity = cosine_similarity(user_vec, tfidf_matrix)
    index = similarity.argmax()
    return df.loc[index, "answer"]

# UI
st.set_page_config(page_title="QA Chatbot", page_icon="🤖")
st.title("🤖 Ask Me Anything Chatbot")

user_q = st.text_input("Enter your question:")

if st.button("Get Answer"):
    if user_q.strip() == "":
        st.warning("Please enter a question!")
    else:
        result = get_answer(user_q)
        st.success(result)
