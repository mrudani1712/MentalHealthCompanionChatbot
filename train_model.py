import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------
# Download NLTK Resources (First time only)
# ---------------------------------------------------

nltk.download('stopwords')
nltk.download('wordnet')

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("mental_health_dataset.csv")

print("\nDataset Loaded Successfully!\n")

print(df.head())

print("\nDataset Shape:", df.shape)

# ---------------------------------------------------
# Text Preprocessing
# ---------------------------------------------------

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess(text):
    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

df["Clean_Text"] = df["Text"].apply(preprocess)

print("\nCleaned Text\n")

print(df[["Text", "Clean_Text"]].head())

# ---------------------------------------------------
# TF-IDF
# ---------------------------------------------------

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["Clean_Text"])

print("\nTF-IDF Shape:", X.shape)

# ---------------------------------------------------
# Label Encoding
# ---------------------------------------------------

encoder = LabelEncoder()

y = encoder.fit_transform(df["Emotion"])

print("\nEmotion Classes:")

print(encoder.classes_)

# ---------------------------------------------------
# Train Test Split
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data:", X_train.shape)

print("Testing Data:", X_test.shape)

# ---------------------------------------------------
# Train Model
# ---------------------------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ---------------------------------------------------
# Predict
# ---------------------------------------------------

y_pred = model.predict(X_test)

# ---------------------------------------------------
# Accuracy
# ---------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")

print(round(accuracy * 100, 2), "%")

# ---------------------------------------------------
# Classification Report
# ---------------------------------------------------

print("\nClassification Report\n")

print(classification_report(y_test, y_pred))

# ---------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.show()

# ---------------------------------------------------
# Test Prediction
# ---------------------------------------------------

print("\n------------------------------------")

message = input("Enter a message: ")

clean_message = preprocess(message)

vector = vectorizer.transform([clean_message])

prediction = model.predict(vector)

emotion = encoder.inverse_transform(prediction)

print("\nPredicted Emotion:", emotion[0])

print("------------------------------------")

# ---------------------------------------------------
# Save Model
# ---------------------------------------------------

joblib.dump(model, "model.pkl")

joblib.dump(vectorizer, "vectorizer.pkl")

joblib.dump(encoder, "label_encoder.pkl")

print("\nFiles Saved Successfully!")

print("model.pkl")

print("vectorizer.pkl")

print("label_encoder.pkl")