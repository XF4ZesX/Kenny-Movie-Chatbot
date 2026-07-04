# 🎬 Personalized Movie Recommendation Chatbot (LINE)

A LINE chatbot that **learns each user's taste** and gives personalized movie
recommendations. It combines three techniques ("three brains"):

1. **Content-based** (TF-IDF + kNN) — movies similar in genre/keywords/plot.
2. **Collaborative filtering** (item-item kNN on MovieLens) — "users who liked X
   also liked Y", learned from real ratings.
3. **Personalization** — combines each user's own like/dislike history **and the
   genres they tend to like** (a per-user genre profile), so two users who both
   like *Inception* get **different** recommendations.

> Goal: real **AI that learns from the user**, not a fixed lookup table.

## How it works

```
You (LINE) → LINE servers → ngrok → Flask (app.py)
                                        ↓
        preferences.py  ←→  recommender.py (content)  +  collaborative.py (CF)
                                        ↓
                        personalized reply, per user 🎯
```

## The three brains

| Brain | File | Learns from | Used when |
|------|------|-------------|-----------|
| Content-based | `recommender.py` | movie genres/keywords/plot (TMDB) | new user (cold start), fallback |
| Collaborative | `collaborative.py` + `cf_model.pkl` | real user ratings (MovieLens) | everyone |
| Personalization | `preferences.py` + `app.py` | this user's likes/dislikes + genre taste | once the user gives feedback |

## Commands (what a user can send)

| Message | The bot does |
|---|---|
| `ชอบ <หนัง>` / `like <movie>` | remember they like it |
| `ไม่ชอบ <หนัง>` / `dislike <movie>` | remember they dislike it |
| `ดูแล้ว <หนัง>` / `watched <movie>` | mark as seen (asks if you liked it); never recommended again |
| `แนะนำ` / `recommend` | personalized picks from their profile |
| `โปรไฟล์` / `profile` | show what the bot learned |
| `ล้าง` / `reset` | forget their profile |
| `<ชื่อหนัง>` | treat it as a like → personalized picks for you |
| `<แนว เช่น Action>` | picks in that genre tuned to you (popular if you're new) |

Typos are handled with fuzzy matching (`intersteller` → `Interstellar`).

## Tech stack

| Part | Tool |
|------|------|
| Language | Python 3.10+ |
| ML | scikit-learn (TF-IDF + kNN), pandas, numpy, scipy |
| Web server | Flask |
| Bot platform | LINE Messaging API (`line-bot-sdk`) |
| Local tunnel | ngrok |
| Datasets | [TMDB 5000 Movies](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) (content) + [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/) (ratings) |

## Project structure

```
AI Movie recommendation/
├── app.py              # Flask + LINE webhook, hybrid logic, commands
├── recommender.py      # content-based (TF-IDF + kNN) + fuzzy title lookup
├── collaborative.py    # uses the trained CF table (cf_model.pkl)
├── train_cf.py         # builds cf_model.pkl from MovieLens (run once)
├── evaluate.py         # precision/recall vs a popularity baseline
├── preferences.py      # per-user like/dislike storage
├── cf_model.pkl        # trained collaborative-filtering table (generated)
├── data/
│   ├── tmdb_5000_movies.csv       # content dataset (Kaggle)
│   └── movielens/ml-latest-small/ # ratings dataset (GroupLens)
├── user_data/          # per-user profiles (generated at runtime)
├── notebooks/
│   └── explore.ipynb   # content-based walkthrough
├── start.sh / stop.sh  # one-command start / stop
├── .env  .gitignore  requirements.txt  README.md  PROGRESS.md
```

## Setup & run

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the datasets
- **TMDB 5000**: download from Kaggle → put `tmdb_5000_movies.csv` in `data/`.
- **MovieLens**: `train_cf.py` expects `data/movielens/ml-latest-small/`. Download
  from https://grouplens.org/datasets/movielens/ (ml-latest-small) and unzip there.

### 3. Train the collaborative-filtering table (once)
```bash
python train_cf.py       # builds cf_model.pkl ("if you like X → Y")
```

### 4. Add your LINE keys
Create `.env` (values from https://developers.line.biz/):
```
LINE_CHANNEL_ACCESS_TOKEN=your_token_here
LINE_CHANNEL_SECRET=your_secret_here
```

### 5. Run + expose
```bash
./start.sh               # starts Flask (port 5001) + ngrok, prints the Webhook URL
```
Paste the printed `https://...ngrok-free.dev/webhook` into the LINE console
(Messaging API tab), enable **Use webhook**, click **Verify**, then chat with the bot.
Stop with `./stop.sh` (or Ctrl+C).

> Note: runs on **port 5001** (macOS reserves 5000 for AirPlay).

## Evaluate the recommender
```bash
python evaluate.py
```
Leave-some-out evaluation with **no data leakage**: split MovieLens ratings into
train/test, build the CF model on train only, hide some of each user's liked
movies, and check how many the recommender surfaces. Reports **precision@N /
recall@N** and compares against a **popularity baseline**:

| Model | precision@10 | recall@10 |
|---|---|---|
| Personalized (ours) | ~0.15 | ~0.20 |
| Popularity baseline | ~0.11 | ~0.13 |

The personalized model beats the non-personalized baseline (~+34% precision),
showing that learning each user's taste actually helps — *AI learning, not automation*.

## How it maps to the course (EGCI461)

- **kNN** — both the content recommender *and* the collaborative filtering
  ("users who liked X also liked Y" = nearest neighbours in rating space).
- **TF-IDF** — turns movie text into features (NLP lecture).
- **Evaluation** — train/test split + precision/recall + a baseline comparison
  (Model Evaluation lecture), via `evaluate.py`.

## Notes / limitations

- **Cold start:** a brand-new user (no feedback yet) gets content-based results
  until they say what they like — normal for every recommender.
- The CF table covers ~1,500 well-rated movies shared by both datasets.
- The datasets are older (TMDB ~2017, MovieLens up to 2018), so very new movies
  aren't included.
