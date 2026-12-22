
import re
import math
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def tokenize(text):
    """
    Match the default token pattern used by
    sklearn TfidfVectorizer.
    """
    return re.findall(r"(?u)\b\w\w+\b", str(text).lower())


# --------------------------------------------------
# MANUAL TF-IDF IMPLEMENTATION
# --------------------------------------------------

def tfidf_manual(documents, document_index):
    """
    Calculate TF-IDF manually.

    TF  = Raw term frequency

    IDF = log((1 + N) / (1 + DF)) + 1

    TF-IDF = TF * IDF

    Final step: L2 normalization.
    """

    if not documents:
        raise ValueError("Documents cannot be empty.")

    if not isinstance(document_index, int):
        raise TypeError("Document index must be an integer.")

    if document_index < 0 or document_index >= len(documents):
        raise IndexError("Document index is out of range.")

    tokenized_docs = [
        tokenize(doc) for doc in documents
    ]

    total_docs = len(tokenized_docs)

    # Count term frequency in selected document.
    term_counts = Counter(
        tokenized_docs[document_index]
    )

    # Calculate document frequency.
    document_frequency = Counter()

    for tokens in tokenized_docs:
        document_frequency.update(set(tokens))

    # Calculate raw TF-IDF.
    raw_tfidf = {}

    for term, tf in term_counts.items():

        df = document_frequency[term]

        idf = math.log(
            (1 + total_docs) / (1 + df)
        ) + 1

        raw_tfidf[term] = tf * idf

    # Calculate L2 norm.
    l2_norm = math.sqrt(
        sum(value ** 2 for value in raw_tfidf.values())
    )

    # Normalize TF-IDF values.
    if l2_norm > 0:

        normalized_tfidf = {
            term: value / l2_norm
            for term, value in raw_tfidf.items()
        }

    else:
        normalized_tfidf = {}

    return normalized_tfidf


# --------------------------------------------------
# MAIN VERIFICATION
# --------------------------------------------------

def main():

    print("Loading ticket dataset...")

    df = pd.read_csv(
        "data/processed/tickets_clean.csv"
    )

    X = df["processed_text"].fillna("")
    y = df["category"]

    # Reproduce the original train-test split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    documents = X_train.tolist()

    print("Training documents:", len(documents))

    # --------------------------------------------------
    # SCIKIT-LEARN TF-IDF
    # --------------------------------------------------

    vectorizer = TfidfVectorizer()

    sklearn_matrix = vectorizer.fit_transform(
        documents
    )

    print(
        "Vocabulary size:",
        len(vectorizer.vocabulary_)
    )

    # --------------------------------------------------
    # MANUAL TF-IDF
    # --------------------------------------------------

    document_index = 0

    manual_result = tfidf_manual(
        documents,
        document_index
    )

    feature_names = vectorizer.get_feature_names_out()

    sklearn_values = (
        sklearn_matrix[document_index]
        .toarray()
        .flatten()
    )

    manual_values = np.array([
        manual_result.get(term, 0.0)
        for term in feature_names
    ])

    max_difference = np.max(
        np.abs(sklearn_values - manual_values)
    )

    matches = np.allclose(
        sklearn_values,
        manual_values,
        atol=1e-10
    )

    print("\n========== MANUAL TF-IDF VERIFICATION ==========")

    print("Training documents:", len(documents))
    print("Vocabulary size:", len(feature_names))

    print(
        "Maximum absolute difference:",
        f"{max_difference:.12f}"
    )

    print(
        "Manual calculation matches sklearn:",
        matches
    )

    # --------------------------------------------------
    # STEP-BY-STEP MATHEMATICAL EXAMPLE
    # --------------------------------------------------

    if manual_result:

        selected_term = max(
            manual_result,
            key=manual_result.get
        )

        tokenized_docs = [
            tokenize(doc) for doc in documents
        ]

        # Term frequency.
        tf = Counter(
            tokenized_docs[document_index]
        )[selected_term]

        # Document frequency.
        df_term = sum(
            selected_term in set(tokens)
            for tokens in tokenized_docs
        )

        # Total documents.
        total_docs = len(tokenized_docs)

        # Smoothed inverse document frequency.
        idf = math.log(
            (1 + total_docs) / (1 + df_term)
        ) + 1

        # Raw TF-IDF.
        raw_score = tf * idf

        # Reconstruct raw TF-IDF values for the selected document.
        term_counts = Counter(
            tokenized_docs[document_index]
        )

        raw_tfidf = {}

        for term, term_tf in term_counts.items():

            term_df = sum(
                term in set(tokens)
                for tokens in tokenized_docs
            )

            term_idf = math.log(
                (1 + total_docs) / (1 + term_df)
            ) + 1

            raw_tfidf[term] = term_tf * term_idf

        # L2 norm.
        norm = math.sqrt(
            sum(value ** 2 for value in raw_tfidf.values())
        )

        # Final normalized score.
        normalized_score = (
            raw_score / norm if norm > 0 else 0.0
        )

        sklearn_score = sklearn_matrix[
            document_index,
            vectorizer.vocabulary_[selected_term]
        ]

        print("\n========== STEP-BY-STEP EXAMPLE ==========")

        print("Selected document:", documents[document_index])
        print("Selected term:", selected_term)

        print("\nTF-IDF calculation:")

        print("Term Frequency (TF):", tf)
        print("Document Frequency (DF):", df_term)
        print("Total Documents (N):", total_docs)

        print(
            "IDF = log((1 + N) / (1 + DF)) + 1"
        )

        print(
            "IDF =",
            round(idf, 6)
        )

        print(
            "Raw TF-IDF = TF * IDF =",
            round(raw_score, 6)
        )

        print(
            "L2 Norm =",
            round(norm, 6)
        )

        print(
            "Normalized TF-IDF =",
            round(normalized_score, 6)
        )

        print(
            "Sklearn TF-IDF =",
            round(float(sklearn_score), 6)
        )

        print(
            "\nFinal numerical match:",
            np.isclose(
                normalized_score,
                float(sklearn_score),
                atol=1e-10
            )
        )


if __name__ == "__main__":
    main()
