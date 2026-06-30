"""
evaluate.py — Measure and tune the movie recommender.

WHY THIS EXISTS (course connection):
  Your Model Evaluation lecture says: don't just build a model — MEASURE it on
  data it didn't "see", and use that measurement to make choices instead of
  guessing. This script does exactly that for the recommender.

HOW WE MEASURE (precision@k, from the information-retrieval slide):
  For a query movie, we ask the recommender for its top-k similar movies, then
  check how many are "relevant". We treat a recommendation as relevant if it
  shares at least one GENRE with the query movie.
      precision@k = (relevant recommendations) / k          ... averaged over many movies

  CAVEAT (stated honestly): genres are part of the features, so this proxy
  naturally rewards genre overlap. It's a simple, explainable signal that maps
  directly to the lecture, and it's still useful for COMPARING configurations.
  We also report the average number of shared genres, which is a finer signal.

WHAT WE TUNE (turning guesses into measured choices):
  - k (how many recommendations) ........ kNN lecture ("choosing k")
  - CountVectorizer vs TF-IDF ........... NLP lecture
  - distance metric (cosine/euclidean/manhattan) ... kNN lecture
  - unigrams vs bigrams ................. NLP lecture (tokenization)
  - feature weighting (genres/keywords heavier than plot)

Run with:  ./venv/bin/python evaluate.py
"""

import ast
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

DATA_PATH = "data/tmdb_5000_movies.csv"
SAMPLE_SIZE = 500          # how many query movies to average over
SEED = 42                  # fixed seed => reproducible results


def parse_names(json_text):
    """Extract the list of names from a JSON-like cell, e.g. ['Action','Drama']."""
    try:
        return [item["name"] for item in ast.literal_eval(json_text)]
    except (ValueError, SyntaxError, TypeError):
        return []


def load_data():
    """Load the CSV and prepare genre/keyword lists + the text 'tags' field."""
    df = pd.read_csv(DATA_PATH)[["title", "genres", "keywords", "overview"]].copy()
    df["overview"] = df["overview"].fillna("")
    df["genre_list"] = df["genres"].apply(parse_names)
    df["keyword_list"] = df["keywords"].apply(parse_names)
    # Drop movies with no genres — we can't judge relevance for them.
    df = df[df["genre_list"].map(len) > 0].reset_index(drop=True)
    return df


def build_tags(df, weighting=False):
    """
    Build the text 'fingerprint' per movie. Spaces inside names are removed so
    'Science Fiction' is treated as one token.
    If weighting=True, repeat genres x3 and keywords x2 so the structured signal
    counts more than the noisy plot text.
    """
    def join(lst):
        return " ".join(n.replace(" ", "") for n in lst)

    g = df["genre_list"].apply(join)
    k = df["keyword_list"].apply(join)
    o = df["overview"]
    if weighting:
        tags = (g + " ") * 3 + (k + " ") * 2 + o
    else:
        tags = g + " " + k + " " + o
    return tags.str.lower()


def evaluate(df, vectorizer, metric, sample_idx, k=5, weighting=False):
    """
    Build the index with the given settings and return (precision@k, avg shared genres).
    """
    tags = build_tags(df, weighting)
    matrix = vectorizer.fit_transform(tags)

    # algorithm='brute' so every metric is compared on equal footing.
    knn = NearestNeighbors(metric=metric, algorithm="brute", n_neighbors=k + 1)
    knn.fit(matrix)

    # Query all sampled movies at once (fast), asking for k+1 (the movie itself + k).
    _, indices = knn.kneighbors(matrix[sample_idx], n_neighbors=k + 1)

    genre_sets = [set(g) for g in df["genre_list"]]
    precisions, shared_counts = [], []
    for row, query_i in enumerate(sample_idx):
        neighbors = [j for j in indices[row] if j != query_i][:k]
        q_genres = genre_sets[query_i]
        hits = sum(1 for j in neighbors if q_genres & genre_sets[j])
        avg_shared = np.mean([len(q_genres & genre_sets[j]) for j in neighbors])
        precisions.append(hits / k)
        shared_counts.append(avg_shared)
    return float(np.mean(precisions)), float(np.mean(shared_counts))


def main():
    print("Loading data...")
    df = load_data()
    print(f"Evaluating on {len(df)} movies (genres available).\n")

    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(len(df), size=min(SAMPLE_SIZE, len(df)), replace=False)

    def tfidf(ngram=(1, 1)):
        return TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=ngram)

    def count(ngram=(1, 1)):
        return CountVectorizer(max_features=5000, stop_words="english", ngram_range=ngram)

    line = "-" * 60

    # --- Experiment 1: choosing k (kNN lecture) ----------------------
    print("=== Experiment 1: precision@k for different k (current setup) ===")
    print("(precision usually DROPS as k grows — the precision/recall trade-off)")
    for k in [1, 3, 5, 10]:
        p, s = evaluate(df, tfidf(), "cosine", sample_idx, k=k)
        print(f"  k={k:<2}  precision@{k} = {p:.3f}   avg shared genres = {s:.2f}")
    print(line)

    # --- Experiment 2: CountVectorizer vs TF-IDF (NLP lecture) -------
    print("=== Experiment 2: CountVectorizer vs TF-IDF (k=5, cosine) ===")
    for name, vec in [("CountVectorizer", count()), ("TF-IDF", tfidf())]:
        p, s = evaluate(df, vec, "cosine", sample_idx, k=5)
        print(f"  {name:<16} precision@5 = {p:.3f}   avg shared = {s:.2f}")
    print(line)

    # --- Experiment 3: distance metric (kNN lecture) ----------------
    print("=== Experiment 3: distance metric (TF-IDF, k=5) ===")
    for metric in ["cosine", "euclidean", "manhattan"]:
        p, s = evaluate(df, tfidf(), metric, sample_idx, k=5)
        print(f"  {metric:<10} precision@5 = {p:.3f}   avg shared = {s:.2f}")
    print(line)

    # --- Experiment 4: unigrams vs bigrams (NLP lecture) ------------
    print("=== Experiment 4: unigrams vs bigrams (TF-IDF, cosine, k=5) ===")
    for name, ng in [("unigrams (1,1)", (1, 1)), ("uni+bigrams (1,2)", (1, 2))]:
        p, s = evaluate(df, tfidf(ng), "cosine", sample_idx, k=5)
        print(f"  {name:<18} precision@5 = {p:.3f}   avg shared = {s:.2f}")
    print(line)

    # --- Experiment 5: feature weighting ----------------------------
    print("=== Experiment 5: plain vs weighted features (TF-IDF, cosine, k=5) ===")
    for name, w in [("plain", False), ("genres x3 + keywords x2", True)]:
        p, s = evaluate(df, tfidf(), "cosine", sample_idx, k=5, weighting=w)
        print(f"  {name:<24} precision@5 = {p:.3f}   avg shared = {s:.2f}")
    print(line)

    # --- Before vs after: baseline vs a tuned configuration ---------
    print("=== Summary: baseline vs tuned ===")
    base_p, base_s = evaluate(df, tfidf(), "cosine", sample_idx, k=5)
    tuned_p, tuned_s = evaluate(df, tfidf((1, 2)), "cosine", sample_idx, k=5, weighting=True)
    print(f"  Baseline (TF-IDF, cosine, unigrams, plain):")
    print(f"      precision@5 = {base_p:.3f}   avg shared = {base_s:.2f}")
    print(f"  Tuned    (TF-IDF, cosine, +bigrams, weighted):")
    print(f"      precision@5 = {tuned_p:.3f}   avg shared = {tuned_s:.2f}")


if __name__ == "__main__":
    main()
