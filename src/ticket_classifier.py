
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer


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


# Load saved model
DEVICE = torch.device("cpu")

checkpoint = torch.load(
    "models/ticket_mlp_v1.pt",
    map_location=DEVICE
)

sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

model = TicketMLP(
    checkpoint["input_size"],
    checkpoint["num_classes"]
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

CLASSES = checkpoint["classes"]


def classify_ticket(text):
    """
    Classify a customer support ticket.

    Returns:
        category: predicted ticket category
        confidence: prediction confidence between 0 and 1
    """

    embedding = sentence_model.encode(
        [str(text)],
        convert_to_numpy=True
    )

    tensor = torch.tensor(
        embedding,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)

    confidence, predicted_index = torch.max(
        probabilities,
        dim=1
    )

    return {
        "category": CLASSES[predicted_index.item()],
        "confidence": round(confidence.item(), 4)
    }


if __name__ == "__main__":

    test_tickets = [
        "my order has not arrived and it is late",
        "I was charged twice for my order",
        "I received the wrong food item",
        "I want to know when my refund will arrive",
        "The food quality was terrible"
    ]

    for ticket in test_tickets:
        result = classify_ticket(ticket)

        print("\nTicket:", ticket)
        print("Prediction:", result["category"])
        print("Confidence:", result["confidence"])
