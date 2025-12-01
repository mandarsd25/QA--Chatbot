QA Chatbot
Project Overview

This project is a Question–Answer Chatbot that replies to user queries using NLP.
The chatbot compares the user's question with a list of existing questions and returns the most similar answer.

Features

Text preprocessing

TF-IDF vectorization for converting text into numerical form

Cosine similarity for finding the closest question

Streamlit web interface for easy interaction

Workflow

Load dataset of questions and answers

Clean and preprocess the text

Convert questions to TF-IDF vectors

Compare user input with dataset questions

Return the most relevant answer

Technologies Used
Category	Tools
Programming Language	Python
NLP	NLTK, TF-IDF
Similarity	Cosine Similarity
Web Framework	Streamlit
How to Run

Install the required libraries:

pip install -r requirements.txt


Run the Streamlit app:

streamlit run app.py
