# AI Movie Recommendation Chatbot — Project Guide

> This file is the master instruction for Claude Code. Follow it phase by phase. The user is a **beginner** — explain every step in plain language before running commands. Confirm with the user before moving to the next phase.

---

## 1. Project Overview

**Goal:** Build a movie recommendation chatbot deployed on LINE.

**How it works:**
1. User sends a movie name or genre to the LINE bot.
2. A Flask webhook receives the message.
3. A KNN model finds the most similar movies.
4. The bot replies with the top 5 recommendations.

**Tech Stack:**
- **Language:** Python 3.10+
- **ML:** scikit-learn (KNN), pandas, numpy
- **Web Server:** Flask
- **Bot Platform:** LINE Messaging API (`line-bot-sdk`)
- **Tunneling (for local dev):** ngrok
- **Dataset:** TMDB 5000 Movies (Kaggle) — has genres, keywords, overview

---

## 2. Project Folder Structure

Create this structure at the start:

```
movie-bot/
├── app.py                  # Flask server + LINE webhook
├── recommender.py          # KNN recommendation logic
├── data/
│   └── tmdb_5000_movies.csv
├── notebooks/
│   └── explore.ipynb       # For testing KNN before connecting LINE
├── .env                    # LINE secrets (DO NOT commit)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. Phase-by-Phase Build Plan

### ✅ Phase 1 — Environment Setup

**What to do:**
1. Create the project folder `movie-bot/`.
2. Create a Python virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate
   ```
3. Create `requirements.txt` with:
   ```
   pandas
   numpy
   scikit-learn
   flask
   line-bot-sdk
   python-dotenv
   ```
4. Install: `pip install -r requirements.txt`

**Explain to user:** what a virtual environment is and why we use it.

---

### ✅ Phase 2 — Get the Dataset

1. Tell the user to download **TMDB 5000 Movies Dataset** from Kaggle:
   https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
2. Place `tmdb_5000_movies.csv` into the `data/` folder.
3. Write a small script to load and preview it (first 5 rows, column names, shape).

---

### ✅ Phase 3 — Build the KNN Recommender (`recommender.py`)

**Pipeline:**
1. **Load data** with pandas.
2. **Clean data:** keep relevant columns (`title`, `genres`, `keywords`, `overview`).
3. **Parse JSON-like columns** — `genres` and `keywords` are stored as JSON strings; extract just the names.
4. **Build a feature string** per movie: combine genres + keywords + overview into one text column called `tags`.
5. **Vectorize** the `tags` column using `CountVectorizer` or `TfidfVectorizer` (sklearn).
6. **Train KNN** with `NearestNeighbors(metric='cosine', n_neighbors=6)` from sklearn.
7. **Write a function:**
   ```python
   def recommend(movie_title: str, top_n: int = 5) -> list[str]:
       """Return top_n movies most similar to movie_title."""
   ```
8. **Add genre-based recommendation:**
   ```python
   def recommend_by_genre(genre: str, top_n: int = 5) -> list[str]:
       """Return top_n movies matching a genre."""
   ```

**Test in a notebook first** (`notebooks/explore.ipynb`) before integrating with Flask.

**Key concepts to explain to the user:**
- What vectorization does (text → numbers).
- What cosine similarity means (angle between vectors = how similar).
- Why KNN works here (find nearest neighbors in feature space).

---

### ✅ Phase 4 — Flask Webhook Server (`app.py`)

**Structure:**
```python
from flask import Flask, request, abort
from linebot import LineBotApi, WebhookHandler
from linebot.exceptions import InvalidSignatureError
from linebot.models import MessageEvent, TextMessage, TextSendMessage
from recommender import recommend, recommend_by_genre
import os
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__)

line_bot_api = LineBotApi(os.getenv('LINE_CHANNEL_ACCESS_TOKEN'))
handler = WebhookHandler(os.getenv('LINE_CHANNEL_SECRET'))

@app.route("/webhook", methods=['POST'])
def webhook():
    signature = request.headers['X-Line-Signature']
    body = request.get_data(as_text=True)
    try:
        handler.handle(body, signature)
    except InvalidSignatureError:
        abort(400)
    return 'OK'

@handler.add(MessageEvent, message=TextMessage)
def handle_message(event):
    user_msg = event.message.text.strip()
    # Logic: detect if input is a genre or movie title
    # Reply with formatted recommendation list
    ...

if __name__ == "__main__":
    app.run(port=5000)
```

**Logic for the message handler:**
- If the input matches a known genre (Action, Comedy, Drama, etc.) → call `recommend_by_genre`.
- Otherwise treat as a movie title → call `recommend`.
- If movie not found → friendly "couldn't find that movie" message.
- Format reply as a numbered list.

---

### ✅ Phase 5 — LINE Bot Setup

Walk the user through:
1. Go to https://developers.line.biz/ → log in → create a **Provider** → create a **Messaging API channel**.
2. From the channel's "Basic settings" tab → copy the **Channel secret**.
3. From "Messaging API" tab → issue and copy the **Channel access token**.
4. Paste both into a `.env` file:
   ```
   LINE_CHANNEL_ACCESS_TOKEN=your_token_here
   LINE_CHANNEL_SECRET=your_secret_here
   ```
5. In the same "Messaging API" tab:
   - Disable "Auto-reply messages" and "Greeting messages".
   - Enable "Webhook".

---

### ✅ Phase 6 — Expose Local Server with ngrok

1. Tell the user to download ngrok from https://ngrok.com/download and sign up for a free account.
2. Run Flask: `python app.py`
3. In another terminal: `ngrok http 5000`
4. Copy the `https://...ngrok.io` URL.
5. In LINE Developer Console → set **Webhook URL** to `https://...ngrok.io/webhook`.
6. Click **Verify** — should return success.
7. Scan the channel's QR code to add the bot as a LINE friend.

---

### ✅ Phase 7 — Test & Polish

- Test with movie titles: "Inception", "The Dark Knight", "Toy Story".
- Test with genres: "Action", "Comedy", "Horror".
- Add error handling for unknown movies.
- Optional polish: format replies with emoji 🎬, use LINE Flex Messages for posters.

---

## 4. Coding Rules for Claude Code

When writing code for this project:

1. **Explain before you code.** The user is a beginner — describe what each block does in 1–2 sentences before writing it.
2. **One file at a time.** Don't generate the whole project in one go. Build → test → next.
3. **Add comments** in the code, especially around ML logic.
4. **No hardcoded secrets** — always use `.env`.
5. **Run and verify** each step before moving on. If something can be tested in a Jupyter cell first, do that.
6. **Ask before installing** new dependencies that aren't in `requirements.txt`.

---

## 5. Common Pitfalls (Watch For These)

- **CSV parsing:** `genres` and `keywords` columns are JSON strings, not lists — use `ast.literal_eval` to parse.
- **Movie title case sensitivity:** lowercase both sides when matching.
- **Missing values:** some movies have empty `overview` — fill with empty string before vectorizing.
- **LINE webhook timeout:** LINE expects a reply within a few seconds. Keep KNN model loaded in memory at startup (not per request).
- **ngrok URL changes** every time you restart it on the free tier — must re-set in LINE console.

---

## 6. Deliverables Checklist

By the end of the project, the user should have:

- [ ] Working KNN recommender tested in a notebook
- [ ] Flask server running locally
- [ ] LINE bot responding to messages
- [ ] `README.md` with how to run the project
- [ ] Short demo video or screenshots for class presentation

---

## 7. Where to Start

**Start with Phase 1.** Ask the user if their Python is installed (`python --version`) before anything else. Walk through each phase, wait for confirmation, then move on.
