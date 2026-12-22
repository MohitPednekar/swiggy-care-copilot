
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


INPUT_FILE = Path("data/processed/policy_chunks_section.json")
OUTPUT_FILE = Path("data/processed/policy_embeddings.npz")

MODEL_NAME = "all-MiniLM-L6-v2"


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("Loading MiniLM model...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    print("Generating policy embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=True
    )

    print("\n========== EMBEDDING RESULTS ==========")
    print("Number of policy chunks:", len(chunks))
    print("Embedding dimensions:", embeddings.shape)
    print("Embedding data type:", embeddings.dtype)

    np.savez_compressed(
        OUTPUT_FILE,
        embeddings=embeddings,
        chunk_ids=np.array([c["chunk_id"] for c in chunks]),
        policy_ids=np.array([c["policy_id"] for c in chunks]),
        texts=np.array(texts)
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
