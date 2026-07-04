"""
collaborative.py — Use the trained collaborative-filtering table (cf_model.pkl).

cf_model.pkl (built by train_cf.py) stores, for each movie, the movies that
"users who liked it also liked". This module turns that shared knowledge into
PERSONAL recommendations by combining a user's WHOLE profile:

  recommend_cf(liked, disliked) =
      add up the neighbours of every movie the user LIKED,
      subtract the neighbours of movies they DISLIKED,
      drop movies they already rated, then rank.

That is why two users who both like "Inception" get different results — their
other likes/dislikes pull the ranking in different directions.
"""

import pickle

_MODEL = None


def _load() -> dict:
    global _MODEL
    if _MODEL is None:
        with open("cf_model.pkl", "rb") as f:
            _MODEL = pickle.load(f)
    return _MODEL


def rank_scored(neighbors: dict, liked, disliked=None, n: int = 5):
    """
    Core ranking: combine the neighbours of a user's whole profile.
    Returns up to n [(title, score)] pairs (score = summed similarity). Pure
    function (takes the neighbours table explicitly) so it can be reused for
    evaluation and for blending with genre affinity.
    """
    disliked = set(disliked or [])
    liked = list(liked)

    scores: dict[str, float] = {}
    # Reward movies liked alongside the user's liked movies.
    for title in liked:
        for neighbor, sim in neighbors.get(title, []):
            scores[neighbor] = scores.get(neighbor, 0.0) + sim
    # Penalise movies liked alongside the user's disliked movies.
    for title in disliked:
        for neighbor, sim in neighbors.get(title, []):
            scores[neighbor] = scores.get(neighbor, 0.0) - sim

    # Never recommend something the user already rated.
    for title in set(liked) | disliked:
        scores.pop(title, None)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(t, s) for t, s in ranked if s > 0][:n]


def rank(neighbors: dict, liked, disliked=None, n: int = 5) -> list[str]:
    """Same as rank_scored but returns titles only."""
    return [t for t, _ in rank_scored(neighbors, liked, disliked, n)]


def recommend_cf_scored(liked, disliked=None, n: int = 5):
    """rank_scored using the saved cf_model.pkl."""
    return rank_scored(_load()["neighbors"], liked, disliked, n)


def recommend_cf(liked, disliked=None, n: int = 5) -> list[str]:
    """
    Personalised recommendations from a user's whole profile (using cf_model.pkl).
    Returns [] if we have no collaborative signal (caller falls back to content).
    """
    return rank(_load()["neighbors"], liked, disliked, n)
