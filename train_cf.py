"""
train_cf.py — Train the Collaborative-Filtering "database".

Builds a table of "users who liked movie X also liked movie Y" from REAL user
ratings (MovieLens), using kNN + cosine (kNN lecture). Saved to cf_model.pkl so
the bot can load it instantly.

The load/build steps are exposed as functions so evaluate.py can reuse them on a
train/test split (no data leakage).

Run once:  ./venv/bin/python train_cf.py
"""

import pickle
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

ML = "data/movielens/ml-latest-small"
TMDB = "data/tmdb_5000_movies.csv"
MIN_RATINGS = 10      # skip movies with too few ratings (unreliable neighbours)
TOP_K = 15            # how many similar movies to store per movie
OUT = "cf_model.pkl"


def load_mapped_ratings():
    """Load MovieLens ratings mapped to TMDB titles.

    Returns (ratings_df, movieid2title). ratings_df keeps only movies that exist
    in our TMDB dataset (so titles match the rest of the bot).
    """
    ratings = pd.read_csv(f"{ML}/ratings.csv")
    links = pd.read_csv(f"{ML}/links.csv").dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype(int)
    tmdb = pd.read_csv(TMDB)[["id", "title"]].dropna()

    id2title = dict(zip(tmdb["id"], tmdb["title"]))
    links["title"] = links["tmdbId"].map(id2title)
    links = links.dropna(subset=["title"])
    movieid2title = dict(zip(links["movieId"], links["title"]))

    ratings = ratings[ratings["movieId"].isin(movieid2title)].copy()
    return ratings, movieid2title


def build_neighbors(ratings, movieid2title, min_ratings=MIN_RATINGS, top_k=TOP_K):
    """Item-item kNN. Returns {title: [(neighbour_title, similarity), ...]}."""
    counts = ratings["movieId"].value_counts()
    popular = counts[counts >= min_ratings].index
    r = ratings[ratings["movieId"].isin(popular)]

    movie_ids = sorted(r["movieId"].unique())
    user_ids = sorted(r["userId"].unique())
    mi = {m: i for i, m in enumerate(movie_ids)}
    ui = {u: i for i, u in enumerate(user_ids)}
    matrix = csr_matrix(
        (r["rating"].astype(float), (r["movieId"].map(mi), r["userId"].map(ui))),
        shape=(len(movie_ids), len(user_ids)),
    )

    k = min(top_k + 1, len(movie_ids))
    knn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=k).fit(matrix)
    distances, indices = knn.kneighbors(matrix, n_neighbors=k)

    neighbors = {}
    for i, m in enumerate(movie_ids):
        recs = []
        for j, d in zip(indices[i], distances[i]):
            if j == i:
                continue
            recs.append((movieid2title[movie_ids[j]], round(1.0 - float(d), 3)))
        neighbors[movieid2title[m]] = recs[:top_k]
    return neighbors


def main():
    ratings, movieid2title = load_mapped_ratings()
    print(f"Ratings mapped to TMDB: {len(ratings)} | users: {ratings['userId'].nunique()}")
    neighbors = build_neighbors(ratings, movieid2title)

    with open(OUT, "wb") as f:
        pickle.dump({"neighbors": neighbors, "titles": sorted(neighbors.keys())}, f)
    print(f"Saved item-item model for {len(neighbors)} movies -> {OUT}\n")

    for t in ["Inception", "Toy Story", "The Dark Knight", "Titanic"]:
        if t in neighbors:
            print(f"People who liked '{t}' also liked:")
            for name, sim in neighbors[t][:5]:
                print(f"   {sim:.2f}  {name}")
            print()


if __name__ == "__main__":
    main()
