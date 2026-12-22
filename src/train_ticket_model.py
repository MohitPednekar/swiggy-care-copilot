
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

RANDOM_STATE = 42


def main():
    df = pd.read_csv("data/processed/tickets_clean.csv")

    X = df["processed_text"].fillna("")
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Fit vectorizer ONLY on training data
    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    print("\n========== TICKET CLASSIFICATION RESULTS ==========")

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Vocabulary size:", len(vectorizer.vocabulary_))

    print("\nAccuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Macro F1:", round(f1_score(y_test, predictions, average="macro"), 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=model.classes_))

    # Save vectorizer and model together
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "model": model,
            "classes": model.classes_.tolist()
        },
        "models/ticket_tfidf_v1.pkl"
    )

    print("\nSaved: models/ticket_tfidf_v1.pkl")


if __name__ == "__main__":
    main()
