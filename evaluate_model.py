import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load trained model and vectorizer
model = joblib.load("sentiment_svm_model.pkl")
vectorizer = joblib.load("sentiment_tfidf_vectorizer.pkl")

# Test dataset
reviews = [
    "This product is excellent",
    "I love this product",
    "Amazing product",
    "Very bad product",
    "The quality is poor",
    "I am disappointed"
]

# Actual labels (0 = Negative, 1 = Positive)
actual = [1, 1, 1, 0, 0, 0]

# Convert text into numerical featuresX
X = vectorizer.transform(reviews)

# Predict sentiment
predicted = model.predict(X)

# Evaluation
print("Accuracy:", accuracy_score(actual, predicted))
print("Precision:", precision_score(actual, predicted, zero_division=0))
print("Recall:", recall_score(actual, predicted, zero_division=0))
print("F1 Score:", f1_score(actual, predicted, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(actual, predicted))

print("\nClassification Report:")
print(classification_report(actual, predicted, zero_division=0))X