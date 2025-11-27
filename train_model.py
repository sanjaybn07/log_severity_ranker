# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.metrics import classification_report
# import joblib

# # Load dataset
# df = pd.read_csv("log_data.csv")

# # Clean dataset
# df = df.dropna(subset=["message", "severity"])
# df['severity'] = df['severity'].str.upper()

# # Features and labels
# X = df["message"]
# y = df["severity"]

# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.5, random_state=42, stratify=y
# )

# # TF-IDF vectorizer
# vectorizer = TfidfVectorizer(
#     max_features=5000,
#     ngram_range=(1, 2),
#     stop_words='english'
# )

# X_train_tfidf = vectorizer.fit_transform(X_train)
# X_test_tfidf = vectorizer.transform(X_test)

# # Model
# model = LogisticRegression(max_iter=1000)
# model.fit(X_train_tfidf, y_train)

# # Evaluate
# y_pred = model.predict(X_test_tfidf)
# print("MODEL PERFORMANCE:")
# print(classification_report(y_test, y_pred))

# # Save model and TF-IDF
# joblib.dump(model, "severity_model.pkl")
# joblib.dump(vectorizer, "vectorizer.pkl")

# print("Training complete. Model saved as severity_model.pkl")
# print("Vectorizer saved as vectorizer.pkl")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
import joblib

# Load dataset
df = pd.read_csv("log_data.csv")

# Clean dataset
df = df.dropna(subset=["message", "severity"])
df['severity'] = df['severity'].str.upper()

# Features and labels
X = df["message"]
y = df["severity"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42, stratify=y
)

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Model (Naive Bayes)
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_test_tfidf)
print("MODEL PERFORMANCE:")
print(classification_report(y_test, y_pred))

# Save model and vectorizer
joblib.dump(model, "severity_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Training complete. Model saved as severity_model.pkl")
print("Vectorizer saved as vectorizer.pkl")
