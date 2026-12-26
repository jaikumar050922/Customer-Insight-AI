
import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from datasets import load_dataset

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("Loading customer review dataset...")

# Load external dataset
dataset = load_dataset("jbeno/sentiment_merged")

# Prepare dataset
data = dataset["train"].to_pandas()

data = data[["sentence", "label"]]
data.columns = ["review", "sentiment"]

data = data.dropna()

data["review"] = data["review"].astype(str).str.strip()

data["sentiment"] = (
    data["sentiment"].astype(str).str.lower().str.strip()
)

data = data[data["review"] != ""]

valid_labels = ["positive", "negative", "neutral"]

data = data[data["sentiment"].isin(valid_labels)]

# Additional domain-specific training examples
extra_reviews = pd.DataFrame({
    "review": [
        "I like this product",
        "I really like this product",
        "I love this product",
        "This product is very good",
        "I am happy with this purchase",
        "Excellent product and good quality",
        "Amazing product highly recommended",
        "I am satisfied with this product",
        "Wonderful product and great service",
        "I will definitely buy again",
        "The product works perfectly",
        "Good value for money",
        "Very useful and reliable product",
        "Fantastic shopping experience",
        "The quality is outstanding",

        "I hate this product",
        "This product is very bad",
        "I am disappointed with this product",
        "Worst product ever",
        "Very poor quality",
        "I am unhappy with this purchase",
        "Terrible product and bad service",
        "I regret buying this product",
        "Completely useless product",
        "Not satisfied with the product",
        "The product stopped working",
        "Waste of money",
        "Very disappointing experience",
        "The delivery was terrible",
        "I will never buy this again",

        "The product has three colours",
        "The package contains two items",
        "I received the product yesterday",
        "The product comes with a manual",
        "This item is available in different sizes",
        "The package contains a charging cable",
        "I ordered this product last week",
        "The product weighs two kilograms",
        "The item is available online",
        "The product has a standard design",
        "The box contains one product",
        "The product is available in stores",
        "The package includes an invoice",
        "This item has a plastic cover",
        "The product comes in a small box"
    ],

    "sentiment": (
        ["positive"] * 15 +
        ["negative"] * 15 +
        ["neutral"] * 15
    )
})

# Split external dataset BEFORE adding extra training examples.
# This protects the test set from the manually added examples.
X = data["review"]
y = data["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Add additional examples to training data only
X_train = pd.concat(
    [X_train, extra_reviews["review"]],
    ignore_index=True
)

y_train = pd.concat(
    [y_train, extra_reviews["sentiment"]],
    ignore_index=True
)

print("\nTraining reviews:", len(X_train))
print("Testing reviews:", len(X_test))

# Define machine learning algorithms
algorithms = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Multinomial Naive Bayes": MultinomialNB(
        alpha=0.5
    ),

    "Linear SVM": LinearSVC(
        C=1.0,
        class_weight="balanced",
        random_state=42
    )
}

results = []
trained_models = {}

print("\nTraining machine learning models...")

for name, algorithm in algorithms.items():

    print("\nTraining:", name)

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=2,
                max_features=100000,
                sublinear_tf=True
            )
        ),

        ("classifier", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[name] = model

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(f1, 4))

# Compare models
results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Select best model using macro F1
best_name = results_df.sort_values(
    "F1 Score",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_name]

best_predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, best_predictions)

macro_f1 = f1_score(
    y_test,
    best_predictions,
    average="macro"
)

print("\nBEST MODEL:", best_name)

# Save model
joblib.dump(
    best_model,
    "models/best_model.pkl"
)

# Classification report
report = classification_report(
    y_test,
    best_predictions,
    labels=["negative", "neutral", "positive"],
    zero_division=0
)

with open(
    "reports/classification_report.txt",
    "w"
) as file:
    file.write(report)

print("\nCLASSIFICATION REPORT")
print(report)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=["negative", "neutral", "positive"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Neutral", "Positive"]
)

fig, ax = plt.subplots(figsize=(7, 5))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Customer Sentiment Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png"
)

plt.close()

# Save model information
info = {
    "best_model": best_name,
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "training_reviews": int(len(X_train)),
    "testing_reviews": int(len(X_test)),
    "classes": ["negative", "neutral", "positive"],
    "comparison": results
}

with open(
    "models/model_info.json",
    "w"
) as file:
    json.dump(info, file, indent=4)

print("\n================================")
print("PROJECT TRAINING COMPLETED!")
print("Best model:", best_name)
print("Test accuracy:", round(accuracy * 100, 2), "%")
print("================================")
