"""
app.py — Flask web server + LINE webhook.

This is the "receptionist" that sits between the LINE app and our
recommender brain (recommender.py):

  1. LINE sends each user message to the /webhook address.
  2. build_reply() decides: is the message a GENRE or a MOVIE TITLE?
  3. It calls the right recommender function and returns a numbered list.
  4. We send that text back to the user on LINE.

Run locally with:  ./venv/bin/python app.py
"""

import os
from flask import Flask, request, abort
from dotenv import load_dotenv

from linebot import LineBotApi, WebhookHandler
from linebot.exceptions import InvalidSignatureError
from linebot.models import MessageEvent, TextMessage, TextSendMessage

from recommender import recommend, recommend_by_genre, list_genres

# Load LINE_CHANNEL_ACCESS_TOKEN and LINE_CHANNEL_SECRET from the .env file.
load_dotenv()

app = Flask(__name__)

# These talk to LINE. The token lets us SEND messages; the secret lets us
# VERIFY that incoming messages really came from LINE.
line_bot_api = LineBotApi(os.getenv("LINE_CHANNEL_ACCESS_TOKEN"))
handler = WebhookHandler(os.getenv("LINE_CHANNEL_SECRET"))

# Build a lowercase set of known genres ONCE at startup, so we can quickly
# tell whether a message is a genre (e.g. "action") or a movie title.
# list_genres() returns names with no spaces, e.g. "ScienceFiction".
KNOWN_GENRES = {g.lower() for g in list_genres()}

# A few friendly aliases people might type for genres.
GENRE_ALIASES = {
    "scifi": "sciencefiction",
    "sci-fi": "sciencefiction",
    "sf": "sciencefiction",
    "romcom": "romance",
    "tv movie": "tvmovie",
}


def _normalize(text: str) -> str:
    """Lowercase and strip spaces/hyphens so 'Science Fiction' -> 'sciencefiction'."""
    return text.strip().lower().replace(" ", "").replace("-", "")


def build_reply(user_msg: str) -> str:
    """
    Turn a user's message into the bot's reply text.
    This is plain Python (no LINE involved), so it's easy to test directly.
    """
    text = user_msg.strip()
    if not text:
        return "🎬 Send me a movie title (like 'Inception') or a genre (like 'Action')!"

    key = _normalize(text)
    key = GENRE_ALIASES.get(key, key)  # apply alias if there is one

    # --- Genre request? -------------------------------------------------
    if key in KNOWN_GENRES:
        recs = recommend_by_genre(key)
        header = f"🎬 Top {len(recs)} {text.title()} movies:"
    # --- Otherwise treat it as a movie title ---------------------------
    else:
        recs = recommend(text)
        if not recs:
            return (
                f"😅 Sorry, I couldn't find \"{text}\".\n"
                "Try another movie title, or a genre like Action, Comedy, "
                "Drama, Horror, or Romance."
            )
        header = f"🎬 Because you like \"{text}\", you might enjoy:"

    # Format the recommendations as a numbered list.
    numbered = "\n".join(f"{i}. {title}" for i, title in enumerate(recs, 1))
    return f"{header}\n{numbered}"


# A simple health-check page so you can open the server in a browser and
# confirm it's running ("It works!" means the server is up).
@app.route("/", methods=["GET"])
def home():
    return "Movie bot is running! 🎬"


# LINE sends incoming messages here as POST requests.
@app.route("/webhook", methods=["POST"])
def webhook():
    # LINE includes a signature header so we can verify the request is genuine.
    signature = request.headers.get("X-Line-Signature", "")
    body = request.get_data(as_text=True)
    try:
        handler.handle(body, signature)
    except InvalidSignatureError:
        abort(400)  # signature didn't match -> reject
    return "OK"


# This runs for every text message a user sends the bot.
@handler.add(MessageEvent, message=TextMessage)
def handle_message(event):
    reply_text = build_reply(event.message.text)
    line_bot_api.reply_message(
        event.reply_token,
        TextSendMessage(text=reply_text),
    )


if __name__ == "__main__":
    # Model loads into memory now (at startup) so replies are fast — important
    # because LINE expects a quick response.
    print("Loading recommender model...")
    list_genres()  # forces the model to build before the first request
    # NOTE: we use port 5001, not 5000 — macOS reserves 5000 for AirPlay Receiver.
    print("Ready! Starting server on http://localhost:5001")
    app.run(port=5001)
