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
| `app.py` | Flask + LINE webhook; hybrid logic + commands |
| `recommender.py` | Content-based (TF-IDF + kNN) + fuzzy title lookup |
| `collaborative.py` | Uses the trained CF table (`cf_model.pkl`) |
| `train_cf.py` | Builds `cf_model.pkl` from MovieLens (run once) |
| `evaluate.py` | Precision/recall of the recommender vs a popularity baseline |
| `preferences.py` | Per-user like/dislike storage |
| `cf_model.pkl` | Trained collaborative-filtering table (generated) |
| `data/` | `tmdb_5000_movies.csv` (content) + `movielens/` (ratings) |
| `user_data/` | Per-user profiles (generated at runtime) |
| `notebooks/explore.ipynb` | Content-based walkthrough |
| `.env` | LINE secret keys (private) |
| `requirements.txt` | List of Python libraries |
| `start.sh` / `stop.sh` | One-command start / stop |
| `README.md` | Full setup & run guide |

---

## 📈 Day 2 — Evaluation, tuning & a bonus classifier

> Note: the tuning result below still lives in `recommender.py`. The Day-2
> `classifier.py` was removed in Day 3's cleanup, and `evaluate.py` was rewritten
> to evaluate the new hybrid recommender (see Day 3).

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

## 🚀 Day 3 — Pivot to a personalized hybrid recommender

Professor's feedback: it must be **"AI learning, not automation"** — the bot has
to *learn each user's taste* (each user different), and use a pre-trained ratings
database ("if you like X you'll like Y"). So we upgraded from a single
content-based recommender to a **hybrid**:

- **Collaborative filtering** — `train_cf.py` builds an item-item kNN table from
  **MovieLens** ratings → `cf_model.pkl` ("users who liked X also liked Y"),
  used via `collaborative.py`. This is the "trained database".
- **Personalization** — `preferences.py` stores each user's likes/dislikes; the
  bot combines their *whole profile*, so two users who both like *Inception* get
  **different** recommendations (verified).
- **Genre profile (collaborative + categories)** — the bot learns which genres a
  user likes (from their liked/disliked movies *and* from genres they type, which
  are saved to their profile) and blends that genre taste into the collaborative
  ranking. Typed genres are interleaved into recommendations so they actually
  appear (not just re-ranked); `profile` / `recommend` show the user's top genres.
- **Everything personalized** — typing a movie name is treated as a like (learns
  every time), and typing a genre gives picks in that genre tuned to the user
  (popular only as a cold-start fallback). Removed the old non-personalized
  "movies similar to X" lookup so no input returns a fixed answer for everyone.
- **Watched tracking** — `watched <movie>` marks a film as seen (never
  recommended again) and asks *"did you like it?"* (👍/👎/⏭️ buttons) to keep
  learning. Invalid inputs (unknown/empty titles) are handled with clear messages.
- **New bot commands** — `ชอบ` / `ไม่ชอบ` / `แนะนำ` / `โปรไฟล์` / `ล้าง`, plus fuzzy
  title matching and genre browsing.
- **Cleanup (compact + clean)** — removed unused files (`preview_data.py`,
  40MB unused credits CSV, the reference neural-CF notebook, and the content-era
  `evaluate.py` / `classifier.py` / `evaluation.ipynb`) and dead functions.

## 📊 Evaluation result (`evaluate.py`)

Leave-some-out, no data leakage (CF built on the train split only), precision/recall
vs a popularity baseline, on ~568 MovieLens users:

| Model | precision@10 | recall@10 |
|---|---|---|
| **Personalized (ours)** | **0.150** | **0.195** |
| Popularity baseline (no learning) | 0.112 | 0.128 |

The personalized model beats the non-personalized baseline by **~+34%** on
precision → learning each user's taste genuinely helps = **AI learning, not
automation** (the professor's requirement, now backed by a number).

## 💡 Optional next steps

1. **Flex Messages with posters** — fancy cards instead of plain text.
2. **English UI + Quick Reply buttons** — done ✅ (bot replies in English with
   tappable buttons; accepts many phrasings).
3. **Presentation slides** — content vs collaborative vs personalization + the
   evaluation numbers.
