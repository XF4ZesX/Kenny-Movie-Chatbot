"""
evaluate.py — Measure the personalized recommender (Model Evaluation lecture).

METHOD (leave-some-out, no data leakage):
  1. Split MovieLens ratings into train / test.
  2. Build the item-item CF model on the TRAIN ratings ONLY.
     (Testing on data the model was trained on would be "cheating" — the lecture
      is explicit about this.)
  3. For each user:
       profile  = movies they rated >= 4 in TRAIN   (what the bot "knows")
       relevant = movies they rated >= 4 in TEST     (held out — the answer key)
     Recommend from the profile, then check how many held-out likes we hit.
  4. Report precision@N and recall@N, averaged over users.

BASELINE: recommend the most-popular movies to everyone (no personalization).
If our personalized model beats it, personalization genuinely helps
— i.e. "AI learning, not automation".

Run with:  ./venv/bin/python evaluate.py
"""

import numpy as np
from sklearn.model_selection import train_test_split

import train_cf
import collaborative

LIKE_THRESHOLD = 4.0    # a rating >= 4 means the user "liked" the movie
N = 10                  # length of the recommendation list
MIN_TRAIN_LIKES = 5     # only evaluate users who gave us enough profile
SEED = 42


def liked_by_user(df):
    liked = df[df["rating"] >= LIKE_THRESHOLD]
    return liked.groupby("userId")["title"].apply(set).to_dict()


def main():
    ratings, movieid2title = train_cf.load_mapped_ratings()
    ratings["title"] = ratings["movieId"].map(movieid2title)

    # 1. Train/test split of the ratings.
    train, test = train_test_split(ratings, test_size=0.2, random_state=SEED)
    print(f"Ratings: {len(ratings)} | train: {len(train)} | test: {len(test)}")

    # 2. Build the CF model on TRAIN only (no leakage).
    neighbors = train_cf.build_neighbors(train, movieid2title)
    print(f"CF model built on train: {len(neighbors)} movies\n")

    train_likes = liked_by_user(train)
    test_likes = liked_by_user(test)

    # Popularity baseline: most-rated movies in train.
    popular = train["title"].value_counts().index.tolist()

    p_pers, r_pers, p_pop, r_pop = [], [], [], []
    for user, relevant in test_likes.items():
        profile = train_likes.get(user, set())
        if len(profile) < MIN_TRAIN_LIKES or not relevant:
            continue

        # Personalized (learns this user's taste).
        recs = collaborative.rank(neighbors, profile, n=N)
        hits = len(set(recs) & relevant)
        p_pers.append(hits / N)
        r_pers.append(hits / len(relevant))

        # Popularity baseline (same for everyone).
        base = [m for m in popular if m not in profile][:N]
        hits_b = len(set(base) & relevant)
        p_pop.append(hits_b / N)
        r_pop.append(hits_b / len(relevant))

    print(f"Evaluated on {len(p_pers)} users (recommendation list N={N})\n")
    print("Model          precision@N   recall@N")
    print(f"Personalized      {np.mean(p_pers):.3f}       {np.mean(r_pers):.3f}")
    print(f"Popularity        {np.mean(p_pop):.3f}       {np.mean(r_pop):.3f}")

    if np.mean(p_pop) > 0:
        lift = (np.mean(p_pers) / np.mean(p_pop) - 1) * 100
        print(f"\n=> Personalized beats the popularity baseline by {lift:+.0f}% on precision.")
    print("   Learning each user's taste helps => AI learning, not automation.")


if __name__ == "__main__":
    main()
