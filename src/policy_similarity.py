
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

INPUT_FILE = Path("data/processed/policy_embeddings.npz")


def manual_cosine(a, b):
    numerator = np.dot(a, b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return numerator / denominator


def main():
    data = np.load(INPUT_FILE)

    embeddings = data["embeddings"]

    # Compare every possible pair of policy embeddings.
    manual_scores = []
    sklearn_scores = []

    sklearn_matrix = cosine_similarity(embeddings)

    for i in range(len(embeddings)):
        for j in range(i, len(embeddings)):
            manual_score = manual_cosine(
                embeddings[i], embeddings[j]
            )

            sklearn_score = sklearn_matrix[i, j]

            manual_scores.append(manual_score)
            sklearn_scores.append(sklearn_score)

    manual_scores = np.array(manual_scores)
    sklearn_scores = np.array(sklearn_scores)

    differences = np.abs(manual_scores - sklearn_scores)

    print("\n========== COSINE SIMILARITY VERIFICATION ==========")
    print("Number of policy embeddings:", len(embeddings))
    print("Number of pairs tested:", len(manual_scores))
    print("Manual cosine example:", manual_scores[1])
    print("Sklearn cosine example:", sklearn_scores[1])
    print("Maximum absolute difference:", differences.max())

    assert differences.max() < 1e-6, (
        "Cosine similarity verification failed!"
    )

    print("\nRESULT: Manual and sklearn calculations match.")
    print("Verification PASSED.")


if __name__ == "__main__":
    main()
