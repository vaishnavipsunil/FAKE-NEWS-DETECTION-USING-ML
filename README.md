📰 Fake News Detection using NLP
🚀 Project Overview

This project is a Machine Learning based Fake News Detection System that classifies news articles as Fake or Real using Natural Language Processing (NLP) techniques.

The system processes raw news text, converts it into numerical features using TF-IDF Vectorization, and applies classification algorithms such as Naive Bayes and Support Vector Machine (SVM) to make predictions.


🧠 Workflow
News Text
   ↓
Text Cleaning (Stopwords Removal, Lowercasing, etc.)
   ↓
TF-IDF Vectorizer
   ↓
Classification Model (Naive Bayes / SVM)
   ↓
Prediction: Fake or Real

📂 Dataset Information

Dataset Name: WELFake Dataset
Total Records: 72,134 news articles
Classes:
Fake (0)
Real (1)
Features:
title
text
label


⚠️ Due to GitHub file size limitations, the dataset is not included in this repository.

📥 How to Use the Dataset
Download the WELFake Dataset from its original source (e.g., Kaggle or research publication).


🛠 Technologies Used

Python
NLTK
Scikit-learn
TF-IDF Vectorizer
Naive Bayes
Support Vector Machine (SVM)
Pandas
NumPy
