"""
recommender.py — The "brain" of the movie bot.

It learns which movies are similar to each other based on their
genres + keywords + plot, then can answer two questions:

    recommend("Inception")        -> movies similar to Inception
    recommend_by_genre("Action")  -> popular movies in the Action genre

HOW IT WORKS (3 ML ideas, in plain language):
  1. VECTORIZE: turn each movie's text (genres+keywords+plot) into a row of
     numbers, where each number counts how often a word appears.
  2. COSINE SIMILARITY: measure how "close" two movies are by the ANGLE
     between their number-rows. Small angle = very similar.
  3. KNN (K-Nearest Neighbors): to recommend, just grab the movies whose
     number-rows sit closest to the chosen movie's row.

The data is loaded and the model is trained ONCE when this file is first
imported, and then kept in memory (fast replies for the LINE bot).
"""

import ast
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

# Where the dataset lives.
DATA_PATH = "data/tmdb_5000_movies.csv"

# These globals get filled in by _build_model() the first time we need them,
# then reused on every call (so we don't retrain on every message).
_movies = None        # the cleaned DataFrame
_knn = None           # the trained NearestNeighbors model
_matrix = None        # the number-rows (one per movie)


def _parse_names(json_text: str) -> str:
    """
    The 'genres' and 'keywords' columns are stored as JSON-like strings, e.g.
        '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'
    This pulls out just the names and joins them into plain text:
        'Action Adventure'
    Spaces inside a name are removed ("Science Fiction" -> "ScienceFiction")
    so the vectorizer treats it as ONE word, not two.
    """
    try:
        items = ast.literal_eval(json_text)          # safely turn text -> list
        names = [item["name"].replace(" ", "") for item in items]
        return " ".join(names)
    except (ValueError, SyntaxError, TypeError):
        return ""                                    # bad/empty cell -> blank


def _build_model():
    """Load the CSV, clean it, vectorize it, and train KNN. Runs only once."""
    global _movies, _knn, _matrix

    # --- 1. Load --------------------------------------------------------
    df = pd.read_csv(DATA_PATH)

    # --- 2. Keep only the columns we need, and fill any blanks ----------
    df = df[["title", "genres", "keywords", "overview"]].copy()
    df["overview"] = df["overview"].fillna("")       # some plots are empty

    # --- 3. Parse the JSON-ish columns into plain text ------------------
    df["genres_clean"] = df["genres"].apply(_parse_names)
    df["keywords_clean"] = df["keywords"].apply(_parse_names)

    # --- 4. Build one combined text "fingerprint" per movie ------------
    #     genres + keywords + plot, all lowercased.
    #     TUNED (see evaluate.py): we repeat genres x3 and keywords x2 so the
    #     clean, structured signal counts more than the noisy plot text. This
    #     measurably raised our precision@5 on the genre-overlap metric.
    df["tags"] = (
        (df["genres_clean"] + " ") * 3
        + (df["keywords_clean"] + " ") * 2
        + df["overview"]
    ).str.lower()

    # --- 5. Vectorize: text -> numbers ---------------------------------
    #     TF-IDF gives RARE, DISTINCTIVE words more weight and common words
    #     less weight (better matches than plain word-counting).
    #     stop_words='english' drops filler words like "the", "and".
    #     max_features=5000 keeps the 5000 most useful words (manageable size).
    #     ngram_range=(1,2) also captures two-word phrases (e.g. "science fiction").
    #     These settings were chosen by measuring, not guessing (see evaluate.py).
    vectorizer = TfidfVectorizer(
        max_features=5000, stop_words="english", ngram_range=(1, 2)
    )
    matrix = vectorizer.fit_transform(df["tags"])    # shape: (movies, words)

    # --- 6. Train KNN with cosine similarity ---------------------------
    #     n_neighbors=6 because the closest match to a movie is ITSELF;
    #     we ask for 6 so we still have 5 left after removing it.
    knn = NearestNeighbors(metric="cosine", n_neighbors=6)
    knn.fit(matrix)

    # Save into the module-level globals for reuse.
    _movies = df.reset_index(drop=True)
    _matrix = matrix
    _knn = knn


def _ensure_ready():
    """Build the model on first use (lazy loading)."""
    if _knn is None:
        _build_model()


def recommend(movie_title: str, top_n: int = 5) -> list[str]:
    """
    Return up to `top_n` movies most similar to `movie_title`.
    Returns an empty list if the movie isn't in the dataset.
    """
    _ensure_ready()

    # Match the title case-insensitively (so "inception" == "Inception").
    title_lower = movie_title.strip().lower()
    matches = _movies.index[_movies["title"].str.lower() == title_lower].tolist()
    if not matches:
        return []                                    # movie not found

    idx = matches[0]

    # Ask KNN for the nearest rows to this movie's row.
    # We request top_n + 1 because the movie itself will be in the results.
    distances, indices = _knn.kneighbors(_matrix[idx], n_neighbors=top_n + 1)

    # indices[0] is the list of neighbor row-numbers; skip the first one
    # (that's the movie itself).
    neighbor_idxs = indices[0][1:]
    return [_movies.iloc[i]["title"] for i in neighbor_idxs]


def recommend_by_genre(genre: str, top_n: int = 5) -> list[str]:
    """
    Return up to `top_n` movies that belong to `genre`.
    Matches the genre case-insensitively (e.g. "action", "Action").
    """
    _ensure_ready()

    genre_key = genre.strip().lower().replace(" ", "")

    # Keep movies whose cleaned genres contain this genre.
    mask = _movies["genres_clean"].str.lower().str.contains(genre_key, na=False)
    matched = _movies[mask]
    if matched.empty:
        return []

    return matched["title"].head(top_n).tolist()


def list_genres() -> list[str]:
    """Return every genre that appears in the dataset (handy for the bot)."""
    _ensure_ready()
    genres = set()
    for cell in _movies["genres_clean"]:
        for g in cell.split():
            genres.add(g)
    return sorted(genres)


# Quick self-test: run `./venv/bin/python recommender.py` to try it out.
if __name__ == "__main__":
    print("Building model... (first run takes a moment)")
    _ensure_ready()
    print(f"Loaded {len(_movies)} movies.\n")

    print("All genres found:", list_genres(), "\n")

    for title in ["Inception", "The Dark Knight", "Toy Story"]:
        print(f"Movies similar to '{title}':")
        for i, rec in enumerate(recommend(title), 1):
            print(f"  {i}. {rec}")
        print()

    print("Top Action movies:")
    for i, rec in enumerate(recommend_by_genre("Action"), 1):
        print(f"  {i}. {rec}")
