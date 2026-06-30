# 📒 Project Progress — Day 1

A plain-language log of what we built today and how to pick it up. Written so a
friend can read top to bottom and understand exactly where things stand.

---

## What is this project?

An **AI movie recommendation chatbot on LINE**. You message the bot a movie
title (e.g. "Inception") or a genre (e.g. "Action"), and it replies with 5
similar movies. The "brain" is a **KNN (K-Nearest Neighbors)** machine-learning
model that finds movies with similar genres, keywords, and plots.

**Flow:** your phone → LINE servers → ngrok tunnel → Flask app on the laptop →
KNN recommender → reply.

---

## What we finished today ✅

We worked through 7 phases. **All of them are done — the bot ran live on LINE.**

### Phase 1 — Environment setup
- Created the project folders (`data/`, `notebooks/`).
- Created a **virtual environment** (`venv/`) — an isolated "toolbox" so this
  project's libraries don't clash with anything else.
- Installed libraries from `requirements.txt`: pandas, numpy, scikit-learn,
  flask, line-bot-sdk, python-dotenv.

### Phase 2 — Dataset
- Downloaded the **TMDB 5000 Movies** dataset from Kaggle into `data/`.
- Confirmed it loads: 4,803 movies, 20 columns.
- Noticed the `genres`/`keywords` columns are JSON-style text that needs parsing.

### Phase 3 — The recommender brain (`recommender.py`)
- Cleaned the data and built a "tags" text per movie = genres + keywords + plot.
- Turned text into numbers with **TF-IDF** (we chose TF-IDF over plain word
  counting because it gives better, more distinctive matches).
- Trained **KNN with cosine similarity** to find the nearest movies.
- Functions: `recommend(title)`, `recommend_by_genre(genre)`, `list_genres()`.
- Built `notebooks/explore.ipynb` to walk through each step visually.
- Tested: "The Dark Knight" → Batman series, "Toy Story" → its sequels. 👍

### Phase 4 — Flask webhook server (`app.py`)
- Built the web server that receives LINE messages and replies.
- Logic: detect genre vs. movie title → call the right function → reply with a
  numbered list. Handles unknown movies and empty messages gracefully.
- Tested locally (simulated a signed LINE request) before touching LINE.

### Phase 5 — LINE bot setup
- Created a LINE Messaging API channel ("Kenny Movie Bot").
- Put the **Channel access token** and **Channel secret** into `.env`.
- Enabled webhook, turned off auto-reply/greeting.

### Phase 6 — Going live with ngrok
- Installed **ngrok** (a tunnel that gives the laptop a public web address so
  LINE can reach it).
- Connected the ngrok URL to LINE → **Verify succeeded** → bot went live.
- Tested on a real phone: Avatar, Interstellar, Action, etc. — all worked. 🎉

### Phase 7 — Polish
- Wrote `README.md` (how to run the project).
- Wrote `start.sh` / `stop.sh` (one-command start and stop).
- Wrote this progress log.

---

## ⚠️ Important things we learned (gotchas)

1. **Port 5000 is taken on macOS** by the AirPlay Receiver — so the app runs on
   **port 5001** instead.
2. **ngrok's URL** is the public address LINE talks to. It *can* change when you
   restart ngrok. Our `start.sh` always prints the current URL, so just copy
   whatever it shows and paste it into the LINE console.
3. **The dataset is from ~2017**, so newer movies (e.g. *Green Book*, 2018)
   aren't found. That's expected, not a bug.
4. **Secrets** (LINE keys) live in `.env`, which is kept private by `.gitignore`.

---

## 🏃 How to run the bot yourself

> The bot only runs while the laptop is running these two programs. It is
> currently **stopped**.

### Easy way
```bash
cd "/Users/safepattadon/Projects/AI Movie recommendation"
./start.sh
```
It starts everything and prints a Webhook URL. Copy that URL into the LINE
console (Messaging API tab → Webhook URL), click **Verify**, then message the
bot. Press **Ctrl+C** in that window to stop, or run `./stop.sh`.

### Manual way (two Terminal windows)
- Window 1: `cd "..."` → `source venv/bin/activate` → `python app.py`
- Window 2: `ngrok http 5001` → copy the `https://...` URL → paste
  `<url>/webhook` into LINE → Verify.

### Test the recommender without LINE
```bash
./venv/bin/python recommender.py
```

---

## 🗂️ File guide

| File | What it does |
|------|--------------|
| `app.py` | Flask web server + LINE webhook (the "receptionist") |
| `recommender.py` | The KNN recommendation brain (now tuned) |
| `evaluate.py` | Measures + tunes the recommender (precision@k) |
| `classifier.py` | Bonus: Naive Bayes genre classifier |
| `notebooks/explore.ipynb` | Step-by-step ML walkthrough |
| `notebooks/evaluation.ipynb` | Evaluation, tuning & the classifier |
| `data/tmdb_5000_movies.csv` | The movie dataset |
| `.env` | LINE secret keys (private) |
| `requirements.txt` | List of Python libraries |
| `start.sh` / `stop.sh` | One-command start / stop |
| `README.md` | Full setup & run guide |
| `preview_data.py` | Quick dataset preview script |

---

## 📈 Day 2 — Evaluation, tuning & a bonus classifier

Made the AI part rigorous, staying inside the course syllabus (kNN, NLP/TF-IDF,
Model Evaluation lectures).

- **Evaluated** the recommender with **precision@k** (`evaluate.py`) — a
  recommendation counts as relevant if it shares a genre with the query movie.
- **Tuned** it by *measuring* instead of guessing: compared CountVectorizer vs
  TF-IDF, distance metrics, unigrams vs bigrams, and feature weighting. Applied
  the winners (weighted features + bigrams) to `recommender.py`, which raised
  precision@5 from ~0.77 to ~0.97 and also fixed weak cases (e.g. "Inception"
  now returns proper sci-fi).
  - Honest caveat: genres are part of the features, so the metric rewards genre
    overlap — good for comparing configs, not a perfect "human likes it" score.
- **Bonus classifier** (`classifier.py`): a Naive Bayes model that predicts a
  movie's genre from its plot (TF-IDF → Naive Bayes). Evaluated with train/test
  split, 5-fold cross-validation, precision/recall/F1, and a confusion matrix.
  Accuracy ~0.48 vs ~0.29 majority baseline; the confusion matrix shows the
  class-imbalance effect — a textbook example of why accuracy alone misleads.
- Both are written up in `notebooks/evaluation.ipynb` for the presentation.

---

## 💡 Optional next steps (not required — project already works)

1. **Flex Messages with movie posters** — replace the plain text list with fancy
   cards showing posters and ratings (most impressive demo upgrade).
2. **"Did you mean…?" suggestions** — handle misspelled titles.
3. **Presentation slides** — explain TF-IDF + KNN + evaluation with the screenshots.
