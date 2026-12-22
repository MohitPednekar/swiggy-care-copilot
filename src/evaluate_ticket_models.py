
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


class TicketMLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def main():
    df = pd.read_csv("data/processed/tickets_clean.csv")

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=df["category"]
    )

    test_df = df.iloc[test_idx].reset_index(drop=True)

    # TF-IDF model
    tfidf_package = joblib.load("models/ticket_tfidf_v1.pkl")
    vectorizer = tfidf_package["vectorizer"]
    tfidf_model = tfidf_package["model"]

    X_tfidf = vectorizer.transform(test_df["processed_text"].fillna(""))
    tfidf_predictions = tfidf_model.predict(X_tfidf)

    # MiniLM + MLP model
    checkpoint = torch.load(
        "models/ticket_mlp_v1.pt",
        map_location="cpu"
    )

    sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = sentence_model.encode(
        test_df["ticket_text"].fillna("").tolist(),
        convert_to_numpy=True,
        show_progress_bar=True
    )

    mlp = TicketMLP(
        checkpoint["input_size"],
        checkpoint["num_classes"]
    )

    mlp.load_state_dict(checkpoint["model_state_dict"])
    mlp.eval()

    with torch.no_grad():
        logits = mlp(torch.tensor(embeddings, dtype=torch.float32))
        mlp_predictions = torch.argmax(logits, dim=1).numpy()

    actual = test_df["category"].to_numpy()
    classes = checkpoint["classes"]

    print("\n========== MODEL COMPARISON ==========")

    for name, predictions in [
        ("TF-IDF Logistic Regression", tfidf_predictions),
        ("MiniLM + PyTorch MLP", np.array(classes)[mlp_predictions])
    ]:
        print(f"\n{name}")
        print("Accuracy:", round(accuracy_score(actual, predictions), 4))
        print("Macro F1:", round(
            f1_score(actual, predictions, average="macro"), 4
        ))
        print("Incorrect predictions:", int(np.sum(actual != predictions)))

    # Inspect five TF-IDF errors
    errors = test_df.copy()
    errors["actual_category"] = actual
    errors["tfidf_prediction"] = tfidf_predictions
    errors["mlp_prediction"] = np.array(classes)[mlp_predictions]

    errors = errors[
        errors["actual_category"] != errors["tfidf_prediction"]
    ]

    print("\n========== FIVE TF-IDF MISCLASSIFICATIONS ==========")

    if len(errors) == 0:
        print("No TF-IDF errors found.")
    else:
        print(
            errors[
                ["ticket_text", "actual_category",
                 "tfidf_prediction", "mlp_prediction"]
            ].head(5).to_string(index=False)
        )

    errors.to_csv(
        "docs/ticket_classification_errors.csv",
        index=False
    )

    print("\nSaved: docs/ticket_classification_errors.csv")


if __name__ == "__main__":
    main()
