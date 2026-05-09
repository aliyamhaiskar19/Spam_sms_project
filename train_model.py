# train_model.py

import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep useful columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Convert labels
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Input and output
X = df['message']
y = df['label_num']

# Convert text into numbers
vectorizer = TfidfVectorizer(stop_words='english')
X_tfidf = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_tfidf, y)

# Save model
with open("spam_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model trained and saved successfully!")