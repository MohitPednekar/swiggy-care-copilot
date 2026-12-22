
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
from torch.utils.data import DataLoader, TensorDataset


# ---------------- REPRODUCIBILITY ----------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001


# ---------------- MLP MODEL ----------------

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


# ---------------- MAIN TRAINING FUNCTION ----------------

def main():

    print("Loading ticket dataset...")

    df = pd.read_csv("data/processed/tickets_clean.csv")

    texts = df["ticket_text"].fillna("").astype(str).tolist()

    encoder = LabelEncoder()
    labels = encoder.fit_transform(df["category"])

    print("Loading MiniLM model...")

    sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating 384-dimensional embeddings...")

    embeddings = sentence_model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print("Embedding shape:", embeddings.shape)

    # ---------------- TRAIN-TEST SPLIT ----------------

    X_train, X_test, y_train, y_test = train_test_split(
        embeddings,
        labels,
        test_size=0.20,
        random_state=SEED,
        stratify=labels
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # ---------------- INITIALIZE MODEL ----------------

    model = TicketMLP(
        input_size=384,
        num_classes=len(encoder.classes_)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    # ---------------- TRAINING ----------------

    print("\nTraining neural network...")

    loss_history = []

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        loss_history.append({
            "epoch": epoch + 1,
            "training_loss": average_loss
        })

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Loss: {average_loss:.4f}"
            )

    # ---------------- SAVE TRAINING LOSS ----------------

    os.makedirs("docs", exist_ok=True)

    loss_df = pd.DataFrame(loss_history)

    loss_df.to_csv(
        "docs/mlp_training_loss.csv",
        index=False
    )

    print("\nSaved training history: docs/mlp_training_loss.csv")

    # ---------------- EVALUATION ----------------

    print("\nEvaluating neural network...")

    model.eval()

    with torch.no_grad():

        logits = model(X_test)
        predictions = torch.argmax(logits, dim=1)

    y_true = y_test.numpy()
    y_pred = predictions.numpy()

    print("\n========== MLP RESULTS ==========")

    print(
        "Accuracy:",
        round(accuracy_score(y_true, y_pred), 4)
    )

    print(
        "Macro F1:",
        round(f1_score(y_true, y_pred, average="macro"), 4)
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(len(encoder.classes_)),
            target_names=encoder.classes_,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_true,
            y_pred
        )
    )

    # ---------------- SAVE MODEL CHECKPOINT ----------------

    os.makedirs("models", exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": 384,
            "num_classes": len(encoder.classes_),
            "classes": encoder.classes_.tolist(),
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "loss_history": loss_history
        },
        "models/ticket_mlp_v1.pt"
    )

    print("\nSaved model: models/ticket_mlp_v1.pt")
    print("Training completed successfully.")


if __name__ == "__main__":
    main()
