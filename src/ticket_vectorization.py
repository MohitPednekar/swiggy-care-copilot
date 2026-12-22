
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import pairwise_distances


def main():
    df = pd.read_csv("data/processed/tickets_clean.csv")

    texts = df["processed_text"].fillna("")

    # Bag of Words
    bow = CountVectorizer()
    bow_matrix = bow.fit_transform(texts)

    # TF-IDF
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(texts)

    print("\n========== VECTORIZATION RESULTS ==========")

    print("Number of tickets:", len(texts))
    print("BoW vocabulary size:", len(bow.vocabulary_))
    print("BoW matrix shape:", bow_matrix.shape)
    print("BoW sparsity:", 1 - bow_matrix.nnz / (bow_matrix.shape[0] * bow_matrix.shape[1]))

    print("\nTF-IDF vocabulary size:", len(tfidf.vocabulary_))
    print("TF-IDF matrix shape:", tfidf_matrix.shape)
    print("TF-IDF sparsity:", 1 - tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1]))

    # Manual TF-IDF example using the first ticket
    first_text = texts.iloc[0]
    words = first_text.split()

    print("\nFirst ticket:", first_text)
    print("Words:", words)

    print("\nManual TF-IDF values (first ticket):")

    for word in words:
        if word in tfidf.vocabulary_:
            index = tfidf.vocabulary_[word]
            value = tfidf_matrix[0, index]
            print(f"{word}: {value:.6f}")

    print("\nVectorization completed.")


if __name__ == "__main__":
    main()
