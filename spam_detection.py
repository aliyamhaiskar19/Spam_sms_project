import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ML Librarie
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------------
# STEP 1: Load Dataset
# -----------------------------------
df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only useful columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

print("First 5 Rows:")
print(df.head())

# -----------------------------------
# STEP 2: Convert Labels
# ham = 0 , spam = 1
# -----------------------------------
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# -----------------------------------
# STEP 3: Split Data
# -----------------------------------
X = df['message']
y = df['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------
# STEP 4: Convert Text to Numbers
# -----------------------------------
tfidf = TfidfVectorizer(stop_words='english')

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# -----------------------------------
# STEP 5: Train Model
# -----------------------------------
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# -----------------------------------
# STEP 6: Prediction
# -----------------------------------
y_pred = model.predict(X_test_tfidf)

# -----------------------------------
# STEP 7: Accuracy
# -----------------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------------
# STEP 8: Confusion Matrix
# -----------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Spam SMS Detection")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -----------------------------------
# STEP 9: Test Your Own Message
# -----------------------------------
while True:
    msg = input("\nEnter SMS message (or type exit): ")

    if msg.lower() == "exit":
        break

    msg_data = tfidf.transform([msg])
    pred = model.predict(msg_data)

    if pred[0] == 1:
        print("🚨 Spam Message")
    else:
        print("✅ Legitimate Message")