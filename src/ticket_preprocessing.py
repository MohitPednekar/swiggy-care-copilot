
import re
import string
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# Download required NLTK resources
for resource in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(resource, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def clean_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove mentions and hashtags
    text = re.sub(r"@\w+|#\w+", " ", text)

    # Remove order references
    text = re.sub(r"\bord\d+\b", " ", text)

    # Remove punctuation and digits
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_text(text):
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)

    tokens = [
        STEMMER.stem(word)
        for word in tokens
        if word not in STOP_WORDS and word.isalpha()
    ]

    return " ".join(tokens)


def main():
    df = pd.read_csv("data/raw/tickets.csv")

    df["cleaned_text"] = df["ticket_text"].apply(clean_text)
    df["processed_text"] = df["ticket_text"].apply(preprocess_text)

    print("\nOriginal ticket examples:")
    print(df[["ticket_text", "cleaned_text", "processed_text"]].head(5).to_string(index=False))

    print("\nCategory distribution:")
    print(df["category"].value_counts())

    df.to_csv("data/processed/tickets_clean.csv", index=False)

    print("\nSaved: data/processed/tickets_clean.csv")
    print("Total tickets:", len(df))


if __name__ == "__main__":
    main()
