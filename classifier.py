"""
classifier.py — Bonus: predict a movie's GENRE from its plot (text classification).

WHY THIS EXISTS (course connection):
  This is your NLP lecture's "Activity: Text Classification" applied to movies:
      text  --TF-IDF-->  numbers  --Naive Bayes-->  predicted class
  It's a DIFFERENT algorithm (Naive Bayes) doing a DIFFERENT job (classification)
  from the kNN recommender — a second taught technique to showcase.

  It also exercises the Model Evaluation lecture end-to-end:
  train/test split, cross-validation, accuracy, confusion matrix, precision/recall/F1.

TASK:
  Given a movie's overview (plot) + keywords, predict its primary genre.
  We use the FIRST listed genre as the label, and keep only the most common
  genres so the classes are clean.

Run with:  ./venv/bin/python classifier.py
"""

import ast
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = "data/tmdb_5000_movies.csv"
TOP_N_GENRES = 8          # keep the 8 most common primary genres
SEED = 42


def parse_names(json_text):
    try:
        return [item["name"] for item in ast.literal_eval(json_text)]
    except (ValueError, SyntaxError, TypeError):
        return []


def load_data():
    """Prepare text features (plot + keywords) and the label (primary genre)."""
    df = pd.read_csv(DATA_PATH)[["title", "genres", "keywords", "overview"]].copy()
    df["overview"] = df["overview"].fillna("")
    df["genre_list"] = df["genres"].apply(parse_names)
    df["keyword_list"] = df["keywords"].apply(parse_names)

    # Label = the first (primary) genre. Drop movies with no genre.
    df = df[df["genre_list"].map(len) > 0].copy()
    df["primary_genre"] = df["genre_list"].apply(lambda g: g[0])

    # Text features = plot + keyword names (NOT the genres — that would be cheating!).
    df["text"] = (
        df["overview"] + " "
        + df["keyword_list"].apply(lambda lst: " ".join(n.replace(" ", "") for n in lst))
    ).str.lower()

    # Keep only the most common genres so the classes are balanced enough to learn.
    top = df["primary_genre"].value_counts().head(TOP_N_GENRES).index
    df = df[df["primary_genre"].isin(top)].reset_index(drop=True)
    # Drop rows with empty text (nothing to learn from).
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    return df


def main():
    print("Loading data...")
    df = load_data()
    print(f"Movies used: {len(df)}   Genres (classes): {df['primary_genre'].nunique()}\n")
    print("Class distribution (primary genre):")
    print(df["primary_genre"].value_counts().to_string())
    print("-" * 60)

    X, y = df["text"], df["primary_genre"]

    # --- Train/test split (Model Evaluation lecture) -------------------
    # stratify => keep the same genre proportions in train and test.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"Training movies: {len(X_train)}   Test movies: {len(X_test)}")

    # --- Pipeline: TF-IDF -> Naive Bayes (NLP lecture) ----------------
    model = make_pipeline(
        TfidfVectorizer(max_features=5000, stop_words="english"),
        MultinomialNB(),
    )
    model.fit(X_train, y_train)

    # --- Evaluate on the UNSEEN test set ------------------------------
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Baseline: always guess the most common genre (the "limitation of accuracy" slide).
    majority = y_train.value_counts(normalize=True).iloc[0]

    print("-" * 60)
    print(f"Accuracy on test set : {acc:.3f}")
    print(f"Majority-class baseline: {majority:.3f}  (always guess the most common genre)")
    print(f"=> Our model beats the naive baseline by {acc - majority:+.3f}\n")

    # --- Precision / Recall / F1 per genre ----------------------------
    print("Precision / Recall / F1 per genre:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # --- Confusion matrix ---------------------------------------------
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"true:{l}" for l in labels],
                         columns=[f"pred:{l}" for l in labels])
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(cm_df.to_string())
    print("-" * 60)

    # --- Cross-validation (Model Evaluation lecture) ------------------
    print("5-fold cross-validation accuracy (more reliable than one split):")
    scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"  folds = {[f'{s:.3f}' for s in scores]}")
    print(f"  mean  = {scores.mean():.3f}  (+/- {scores.std():.3f})")
    print("-" * 60)

    # --- Quick demo ----------------------------------------------------
    print("Demo predictions (plot -> predicted genre):")
    samples = [
        "A team of soldiers fight aliens invading earth with guns and explosions.",
        "Two people fall in love during a summer vacation in Paris.",
        "A detective investigates a series of mysterious murders in the city.",
    ]
    for text in samples:
        pred = model.predict([text.lower()])[0]
        print(f"  '{text[:55]}...' -> {pred}")


if __name__ == "__main__":
    main()
