"""
recommender.py — The "brain" of the movie bot.

It learns which movies are similar to each other based on their
genres + keywords + plot. Public functions:

    lookup_title("intersteller")       -> find a movie (typo-tolerant)
    recommend_for_indices([idx, ...])  -> movies similar to one or more movies
    recommend_by_genres(["Action"])    -> movies matching one or more genres
    list_genres()                      -> all genres in the dataset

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
import difflib
import numpy as np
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
_title_genres = None  # {title: [genre names]} — for per-user genre profiles
_genre_key2name = None  # {"sciencefiction": "Science Fiction", ...}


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


def _parse_name_list(json_text: str) -> list[str]:
    """Like _parse_names but keeps the ORIGINAL names as a list, e.g.
    ['Action', 'Science Fiction'] — used for readable per-user genre profiles."""
    try:
        return [item["name"] for item in ast.literal_eval(json_text)]
    except (ValueError, SyntaxError, TypeError):
        return []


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
    #     TUNED: we repeat genres x3 and keywords x2 so the clean, structured
    #     signal counts more than the noisy plot text. This was chosen by
    #     measuring precision@5 on genre overlap (not by guessing).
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
    #     These settings were chosen by measuring precision@5, not guessing.
    vectorizer = TfidfVectorizer(
        max_features=5000, stop_words="english", ngram_range=(1, 2)
    )
    matrix = vectorizer.fit_transform(df["tags"])    # shape: (movies, words)

    # --- 6. Train KNN with cosine similarity ---------------------------
    #     n_neighbors=6 because the closest match to a movie is ITSELF;
    #     we ask for 6 so we still have 5 left after removing it.
    knn = NearestNeighbors(metric="cosine", n_neighbors=6)
    knn.fit(matrix)

    # Map each title to its (readable) genre names, for per-user genre profiles.
    global _title_genres, _genre_key2name
    _title_genres = {
        row.title: _parse_name_list(row.genres) for row in df.itertuples()
    }
    # Map a normalized genre key ("sciencefiction") back to its display name.
    all_names = {g for names in _title_genres.values() for g in names}
    _genre_key2name = {n.lower().replace(" ", ""): n for n in all_names}

    # Save into the module-level globals for reuse.
    _movies = df.reset_index(drop=True)
    _matrix = matrix
    _knn = knn


def _ensure_ready():
    """Build the model on first use (lazy loading)."""
    if _knn is None:
        _build_model()


def list_genres() -> list[str]:
    """Return every genre that appears in the dataset (handy for the bot)."""
    _ensure_ready()
    genres = set()
    for cell in _movies["genres_clean"]:
        for g in cell.split():
            genres.add(g)
    return sorted(genres)


def movie_genres(title: str) -> list[str]:
    """Return the (readable) genres of a movie by exact title, e.g. ['Action']."""
    _ensure_ready()
    return _title_genres.get(title, [])


def resolve_genre(key: str) -> str | None:
    """Turn a normalized genre key ('sciencefiction') into its display name
    ('Science Fiction'), or None if it's not a real genre."""
    _ensure_ready()
    return _genre_key2name.get(key)


# ---------------------------------------------------------------------------
# Newer helpers: fuzzy title lookup, multi-movie & multi-genre recommendations
# ---------------------------------------------------------------------------

def lookup_title(query: str, cutoff: float = 0.72):
    """
    Find a movie in our dataset that matches `query`.

    First tries an EXACT (case-insensitive) match. If that fails, it falls back
    to FUZZY matching using text similarity (difflib) — so a typo like
    "intersteller" still finds "Interstellar". This is the 'closeness search'
    against our database.

    Returns a dict {index, title, corrected} or None if nothing is close enough.
      - corrected=False  -> exact match
      - corrected=True   -> fuzzy match (we auto-corrected a typo)
    """
    _ensure_ready()
    q = query.strip().lower()
    if not q:
        return None

    titles_lower = _movies["title"].str.lower()

    # 1) Exact match.
    exact = _movies.index[titles_lower == q].tolist()
    if exact:
        i = exact[0]
        return {"index": i, "title": _movies.iloc[i]["title"], "corrected": False}

    # 2) Fuzzy match — closest title above the similarity cutoff (0..1).
    close = difflib.get_close_matches(q, titles_lower.tolist(), n=1, cutoff=cutoff)
    if close:
        i = titles_lower[titles_lower == close[0]].index[0]
        return {"index": i, "title": _movies.iloc[i]["title"], "corrected": True}

    return None


def recommend_for_indices(indices, top_n: int = 5) -> list[str]:
    """
    Recommend movies similar to ONE OR MORE movies (given by row index).
    For multiple movies we average their fingerprints (the 'centroid') and find
    the movies closest to that average — i.e. similar to all of them combined.
    The input movies themselves are excluded from the results.
    """
    _ensure_ready()
    indices = list(indices)

    # Average the chosen movies' vectors into a single query vector.
    query_vec = np.asarray(_matrix[indices].mean(axis=0))

    # Ask for extra neighbors so we still have top_n after removing the inputs.
    _, neighbors = _knn.kneighbors(query_vec, n_neighbors=top_n + len(indices))

    exclude = set(indices)
    results = []
    for j in neighbors[0]:
        if j not in exclude:
            results.append(_movies.iloc[j]["title"])
        if len(results) >= top_n:
            break
    return results


def recommend_by_genres(genres, top_n: int = 5) -> list[str]:
    """
    Return up to `top_n` movies matching one or more genres.
    Prefers movies that match ALL requested genres; if none do, falls back to
    movies matching ANY of them.
    """
    _ensure_ready()
    keys = [g.strip().lower().replace(" ", "") for g in genres if g.strip()]
    if not keys:
        return []

    genres_lower = _movies["genres_clean"].str.lower()

    # Match ALL requested genres (intersection).
    mask_all = pd.Series(True, index=_movies.index)
    for k in keys:
        mask_all &= genres_lower.str.contains(k, na=False)

    matched = _movies[mask_all]
    if matched.empty:
        # Fall back to ANY genre (union).
        mask_any = pd.Series(False, index=_movies.index)
        for k in keys:
            mask_any |= genres_lower.str.contains(k, na=False)
        matched = _movies[mask_any]

    return matched["title"].head(top_n).tolist()


# Quick self-test: run `./venv/bin/python recommender.py` to try it out.
if __name__ == "__main__":
    print("Building model... (first run takes a moment)")
    _ensure_ready()
    print(f"Loaded {len(_movies)} movies.\n")

    print("All genres found:", list_genres(), "\n")

    for title in ["Inception", "The Dark Knight", "Toy Story"]:
        hit = lookup_title(title)
        recs = recommend_for_indices([hit["index"]]) if hit else []
        print(f"Movies similar to '{title}':")
        for i, rec in enumerate(recs, 1):
            print(f"  {i}. {rec}")
        print()

    print("Top Action + Comedy movies:")
    for i, rec in enumerate(recommend_by_genres(["Action", "Comedy"]), 1):
        print(f"  {i}. {rec}")
