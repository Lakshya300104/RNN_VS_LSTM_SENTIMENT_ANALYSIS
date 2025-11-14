import pandas as pd
import numpy as np
import re
import spacy
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
import os
import json
from datetime import datetime

# spaCy model
nlp = spacy.load("en_core_web_sm")
STOPWORDS = nlp.Defaults.stop_words

MAX_VOCAB = 20000
MAX_LEN = 200

LOG_DIR = "outputs/logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "preprocess_logs.txt")

def log(msg):
    print(msg)
    with open(LOG_FILE, "a") as f:
        f.write(f"{datetime.now()} — {msg}\n")

def clean_text(text):
    # remove HTML, lowercase, remove non-letters, collapse spaces
    text = BeautifulSoup(text, "html.parser").get_text()
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def lemmatize_text(text):
    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if token.lemma_ not in STOPWORDS and token.lemma_.strip() != ""
    ]
    return " ".join(tokens)

def build_vocab(texts, max_vocab=MAX_VOCAB):
    word_freq = {}
    for sent in texts:
        for w in sent.split():
            word_freq[w] = word_freq.get(w, 0) + 1

    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for i, (w, _) in enumerate(sorted_words[: max_vocab - 2]):
        vocab[w] = i + 2
    return vocab

def text_to_sequence(text, vocab):
    return [vocab.get(w, vocab["<UNK>"]) for w in text.split()]

def pad_sequence(seq, max_len=MAX_LEN):
    if len(seq) >= max_len:
        return seq[:max_len]
    return seq + [0] * (max_len - len(seq))

def preprocess_pipeline():
    log("=== PREPROCESSING STARTED ===")

    log("Loading imdb.csv ...")
    df = pd.read_csv("imdb.csv")
    log(f"Dataset loaded with {df.shape[0]} rows")

    log("Cleaning text (lowercase, HTML strip, punctuation removal)...")
    df["review"] = df["review"].apply(clean_text)

    log("Lemmatizing with spaCy and removing stopwords...")
    df["review"] = df["review"].apply(lemmatize_text)

    log("Mapping 'positive'/'negative' → 1/0 ...")
    df["sentiment"] = df["sentiment"].map({"positive": 1, "negative": 0})

    reviews = df["review"].values
    labels = df["sentiment"].values

    log("Building vocabulary...")
    vocab = build_vocab(reviews)
    json.dump(vocab, open("vocab.json", "w"))
    log(f"Vocab saved with size {len(vocab)} in vocab.json")

    log("Converting text → integer sequences...")
    sequences = [text_to_sequence(t, vocab) for t in reviews]
    sequences = [pad_sequence(seq) for seq in sequences]

    X = np.array(sequences)
    y = np.array(labels)

    log("Train/validation split 80/20...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    log("=== PREPROCESSING COMPLETED ===")
    return X_train, X_val, y_train, y_val, vocab

if __name__ == "__main__":
    preprocess_pipeline()
