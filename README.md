# 🎬 AI Movie Recommendation Chatbot (LINE)

A movie recommendation chatbot for the **LINE** messaging app. Send it a movie
title or a genre, and it replies with 5 similar movies — powered by a
**K-Nearest Neighbors (KNN)** machine-learning model.

## How it works

```
You (on LINE) → LINE servers → ngrok tunnel → Flask server (app.py)
                                                     ↓
                                          recommender.py (KNN model)
                                                     ↓
                                      reply: top 5 similar movies 🎬
```

1. You send a message (e.g. "Inception" or "Action") to the LINE bot.
2. LINE forwards it to our Flask webhook (`app.py`).
3. The KNN model (`recommender.py`) finds the most similar movies.
4. The bot replies with a numbered list.

## Tech stack

| Part | Tool |
|------|------|
| Language | Python 3.10+ |
| Machine learning | scikit-learn (TF-IDF + KNN), pandas, numpy |
| Web server | Flask |
| Bot platform | LINE Messaging API (`line-bot-sdk`) |
| Local tunnel | ngrok |
| Dataset | [TMDB 5000 Movies](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) |

## How the recommender works (the ML part)

1. **Build a "tags" text** for each movie = its genres + keywords + plot overview.
2. **Vectorize** that text with **TF-IDF** (turns words into numbers; rare,
   distinctive words count more than common ones).
3. **KNN with cosine similarity** finds the movies whose number-vectors point
   in the most similar direction (smallest angle = most alike).

## Project structure

```
AI Movie recommendation/
├── app.py              # Flask server + LINE webhook
├── recommender.py      # KNN recommendation logic
├── evaluate.py         # measure + tune the recommender (precision@k)
├── classifier.py       # bonus: Naive Bayes genre classifier
├── preview_data.py     # Quick dataset preview script
├── data/
│   └── tmdb_5000_movies.csv   # dataset (download from Kaggle)
├── notebooks/
│   ├── explore.ipynb      # step-by-step ML walkthrough
│   └── evaluation.ipynb   # evaluation, tuning & the classifier
├── .env                # LINE secrets (NOT committed)
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick start (the easy way)

Once everything below is set up the first time, you can start and stop the bot
with one command each:

```bash
./start.sh    # starts Flask + ngrok, prints the Webhook URL to paste into LINE
./stop.sh     # stops everything
```
Press `Ctrl+C` in the `start.sh` window to stop it too. Each time you start,
copy whatever Webhook URL it prints into the LINE console and click Verify.

## Setup & run (manual, step by step)

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the dataset
Download [TMDB 5000 Movies](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
and put `tmdb_5000_movies.csv` into the `data/` folder.

### 3. Add your LINE keys
Create a `.env` file (get the values from https://developers.line.biz/):
```
LINE_CHANNEL_ACCESS_TOKEN=your_token_here
LINE_CHANNEL_SECRET=your_secret_here
```

### 4. Run the server
```bash
python app.py
```
> Note: runs on **port 5001** (macOS reserves port 5000 for AirPlay).

### 5. Expose it with ngrok (in a second terminal)
```bash
ngrok http 5001
```
Copy the `https://...ngrok-free.dev` URL, then in the LINE Developer Console
(Messaging API tab) set the **Webhook URL** to:
```
https://<your-ngrok-url>/webhook
```
Enable **Use webhook**, turn **off** Auto-reply & Greeting messages, click
**Verify**, then scan the channel's QR code to add the bot as a friend.

> ⚠️ The free ngrok URL changes every restart — re-paste it into the LINE
> console each time you restart ngrok.

## Try it

Send the bot:
- Movie titles: `Inception`, `The Dark Knight`, `Toy Story`, `Interstellar`
- Genres: `Action`, `Comedy`, `Horror`, `Romance`, `Science Fiction`

## Test the recommender without LINE
```bash
python recommender.py     # runs a built-in self-test
```

## Evaluate & tune the recommender (Model Evaluation lecture)
```bash
python evaluate.py        # precision@k experiments + before/after tuning
```
Measures the recommender with **precision@k** (a recommendation counts as
relevant if it shares a genre with the query movie) and compares settings
(CountVectorizer vs TF-IDF, distance metric, unigrams vs bigrams, feature
weighting). Tuning the settings this way improved precision@5 from ~0.77 to
~0.97. The current `recommender.py` uses the tuned config (weighted features +
bigrams).

> Caveat: genres are part of the features, so this proxy rewards genre overlap.
> It's a simple, explainable signal that's useful for *comparing* configurations.

## Bonus: predict genre from plot (Naive Bayes — NLP lecture)
```bash
python classifier.py      # TF-IDF -> Naive Bayes text classifier
```
A different algorithm doing a different job: predict a movie's primary genre
from its plot text. Evaluated with train/test split, cross-validation,
precision/recall/F1, and a confusion matrix. It beats the majority-class
baseline (~0.48 vs ~0.29) and the confusion matrix shows the class-imbalance
effect (rare genres are hard) — a good illustration of why accuracy alone is
misleading.

## Notes / limitations
- The dataset is from ~2017, so newer movies (e.g. *Green Book*, 2018) aren't
  included.
- Movie titles must match the dataset (matching is case-insensitive).
- The recommender is **content-based** (matches shared words). Capturing *meaning*
  (e.g. synonyms) would need word embeddings, and personalization would need
  collaborative filtering — both beyond the current scope.
