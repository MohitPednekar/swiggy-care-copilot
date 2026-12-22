
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# CONFIGURATION
# =====================================================

CHUNKS_FILE = Path("data/processed/policy_chunks_section.json")
EMBEDDINGS_FILE = Path("data/processed/policy_embeddings.npz")
STORE_FILE = Path("data/processed/policy_store.json")

MODEL_NAME = "all-MiniLM-L6-v2"

# Hybrid weights
SEMANTIC_WEIGHT = 0.60
KEYWORD_WEIGHT = 0.40

# Cached objects
model = None
tfidf_vectorizer = None
tfidf_matrix = None
tfidf_cache_key = None


# =====================================================
# LOAD MINILM MODEL ONCE
# =====================================================

def get_model():

    global model

    if model is None:
        print("Loading MiniLM model...")
        model = SentenceTransformer(MODEL_NAME)

    return model


# =====================================================
# CREATE POLICY STORE
# =====================================================

def create_store():

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    data = np.load(EMBEDDINGS_FILE)
    embeddings = data["embeddings"]

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Policy chunks and embeddings count do not match."
        )

    store = []

    for i, chunk in enumerate(chunks):

        store.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "embedding": embeddings[i].tolist()
        })

    with open(STORE_FILE, "w", encoding="utf-8") as file:
        json.dump(
            store,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("Policy store created:", STORE_FILE)
    print("Total stored policies:", len(store))

    return store


# =====================================================
# LOAD EXISTING POLICY STORE
# =====================================================

def load_store():

    if not STORE_FILE.exists():
        return create_store()

    with open(STORE_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# =====================================================
# MANUAL COSINE SIMILARITY
# =====================================================

def cosine_similarity_manual(a, b):

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# =====================================================
# CACHE TF-IDF POLICY REPRESENTATIONS
# =====================================================

def get_tfidf_features(store):

    global tfidf_vectorizer
    global tfidf_matrix
    global tfidf_cache_key

    policy_texts = tuple(
        chunk["text"] for chunk in store
    )

    # Rebuild only if the policy documents have changed.
    if (
        tfidf_vectorizer is None
        or tfidf_matrix is None
        or tfidf_cache_key != policy_texts
    ):

        print("Building TF-IDF policy index...")

        tfidf_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        tfidf_matrix = tfidf_vectorizer.fit_transform(
            policy_texts
        )

        tfidf_cache_key = policy_texts

    return tfidf_vectorizer, tfidf_matrix


# =====================================================
# HYBRID POLICY RETRIEVAL
# =====================================================


def retrieve(query, k=3, store=None):

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string."
        )

    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    if store is None:
        store = load_store()

    if not store:
        return []

    query_lower = query.lower()

    # ---------- Semantic similarity ----------

    embedding_model = get_model()

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=False
    )[0]

    semantic_scores = []

    for chunk in store:
        score = cosine_similarity_manual(
            query_embedding,
            chunk["embedding"]
        )
        semantic_scores.append(score)

    # ---------- Keyword similarity ----------

    vectorizer, policy_matrix = get_tfidf_features(store)

    query_matrix = vectorizer.transform([query])

    keyword_scores = cosine_similarity(
        query_matrix,
        policy_matrix
    )[0]

    # ---------- Intent detection ----------

    wrong_item_phrases = [
        "wrong item",
        "wrong food",
        "missing item",
        "missing food",
        "incorrect item",
        "received the wrong",
        "item was missing",
        "items were missing"
    ]

    unresolved_phrases = [
        "not been resolved",
        "not resolved",
        "unresolved complaint",
        "complaint is pending",
        "complaint remains pending",
        "issue is still pending",
        "no resolution",
        "not received a resolution",
        "escalate my complaint",
        "escalation"
    ]

    is_wrong_item_query = any(
        phrase in query_lower
        for phrase in wrong_item_phrases
    )

    is_unresolved_query = any(
        phrase in query_lower
        for phrase in unresolved_phrases
    )

    # ---------- Combine and rerank scores ----------

    results = []

    for i, chunk in enumerate(store):

        semantic_score = float(semantic_scores[i])
        keyword_score = float(keyword_scores[i])

        combined_score = (
            SEMANTIC_WEIGHT * semantic_score
            + KEYWORD_WEIGHT * keyword_score
        )

        intent_boost = 0.0

        policy_id = chunk["policy_id"]

        # Wrong or missing items belong to P03.
        if is_wrong_item_query and policy_id == "P03":
            intent_boost = 0.10

        # Unresolved complaints belong to P12.
        elif is_unresolved_query and policy_id == "P12":
            intent_boost = 0.10

        rerank_score = combined_score + intent_boost

        results.append({

            "policy_id": policy_id,
            "chunk_id": chunk["chunk_id"],

            # Preserve compatibility with existing code.
            "score": semantic_score,

            "semantic_score": semantic_score,
            "keyword_score": keyword_score,
            "combined_score": float(combined_score),

            # Additional intent-aware ranking fields.
            "intent_boost": intent_boost,
            "rerank_score": float(rerank_score),

            "text": chunk["text"]
        })

    # Rank using the intent-aware score.
    results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return results[:min(k, len(results))]


# =====================================================
# MAIN TEST
# =====================================================

def main():

    store = create_store()

    test_queries = [
        "My food delivery arrived 45 minutes late. Do I get compensation?",
        "How long does a UPI refund take?",
        "I received the wrong food item. What should I do?",
        "My food arrived cold. Can I get a refund?",
        "Money was deducted but my order was not confirmed.",
        "Can I pay cash for an order worth 2500 rupees?",
        "What happens if I cancel after the restaurant accepts?",
        "Can I combine two promo codes?",
        "How can I change my registered mobile number?",
        "The app keeps freezing. How do I fix it?",
        "What benefits do Gold members receive?",
        "My complaint has not been resolved for 48 hours."
    ]

    print("\n========== HYBRID RETRIEVAL TEST ==========")

    for query in test_queries:

        results = retrieve(
            query=query,
            k=3,
            store=store
        )

        print("\nQuestion:", query)

        for rank, result in enumerate(results, start=1):

            print(
                f"{rank}. {result['policy_id']} "
                f"| Semantic: {result['semantic_score']:.4f}"
                f" | Keyword: {result['keyword_score']:.4f}"
                f" | Combined: {result['combined_score']:.4f}"
            )


if __name__ == "__main__":
    main()
