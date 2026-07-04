"""
app.py — Flask web server + LINE webhook (hybrid, personalised recommender).

The bot learns each user's taste and gives PERSONAL recommendations. It is
forgiving about how users phrase things and always shows tappable Quick Reply
buttons, so a first-time user isn't lost.

What a user can do (English or Thai, many phrasings accepted):
    like Inception   / i like ... / love ... / ชอบ ...      -> remember a like
    dislike Titanic  / hate ...   / ไม่ชอบ ...              -> remember a dislike
    watched Inception / seen ... / ดูแล้ว ...               -> mark seen, then ask if you liked it
    recommend        / suggest / what should i watch / แนะนำ -> personal picks
    profile          / my list / โปรไฟล์                    -> what the bot learned
    reset            / clear / ล้าง                          -> forget the profile
    <movie title>                                            -> treat as a like, then recommend for you
    <genre e.g. Action>                                     -> picks in that genre, tuned to the user
    hi / hello / help / menu                                -> show help

Three "brains" combine (recommender.py / collaborative.py):
  1. content-based (TF-IDF + kNN)   — cold start / fallback
  2. collaborative (item-item kNN)  — "if you like X you'll like Y" (MovieLens)
  3. personalisation                — combines the user's whole like/dislike history

Run locally with:  ./venv/bin/python app.py
"""

import os
import re
from flask import Flask, request, abort
from dotenv import load_dotenv

from linebot import LineBotApi, WebhookHandler
from linebot.exceptions import InvalidSignatureError
from linebot.models import (
    MessageEvent, TextMessage, TextSendMessage,
    QuickReply, QuickReplyButton, MessageAction,
)

import recommender
import collaborative
import preferences

load_dotenv()
app = Flask(__name__)

line_bot_api = LineBotApi(os.getenv("LINE_CHANNEL_ACCESS_TOKEN"))
handler = WebhookHandler(os.getenv("LINE_CHANNEL_SECRET"))

KNOWN_GENRES = {g.lower() for g in recommender.list_genres()}
GENRE_ALIASES = {
    "scifi": "sciencefiction", "sci-fi": "sciencefiction", "sf": "sciencefiction",
    "romcom": "romance", "tv movie": "tvmovie",
}

# Tappable buttons shown under every reply — so new users always have options.
QUICK_REPLY = QuickReply(items=[
    QuickReplyButton(action=MessageAction(label="🎯 Recommend", text="recommend")),
    QuickReplyButton(action=MessageAction(label="🎬 Action", text="Action")),
    QuickReplyButton(action=MessageAction(label="😂 Comedy", text="Comedy")),
    QuickReplyButton(action=MessageAction(label="📋 My list", text="profile")),
    QuickReplyButton(action=MessageAction(label="❓ Help", text="help")),
])

HELP = (
    "🎬 Hi! I'm your movie bot — I learn what you like and suggest films.\n\n"
    "Try:\n"
    '• "like Inception"  — tell me a movie you like\n'
    '• "recommend"  — I\'ll suggest films for you\n'
    '• "Inception"  — I\'ll note you like it & recommend for you\n'
    '• "Action"  — picks in that genre, tuned to you\n'
    '• "watched Inception"  — mark as seen (I\'ll ask if you liked it)\n'
    '• "profile"  — see what I\'ve learned  |  "reset"  — start over\n\n'
    "The more you tell me, the better I get! 😊  (Tip: use the buttons below)"
)

# --- command vocabularies (English + Thai) --------------------------------
GREETINGS = {"hi", "hello", "hey", "help", "start", "menu", "?", "commands",
             "สวัสดี", "หวัดดี", "เมนู", "ช่วย", "ช่วยด้วย"}
RECOMMEND_CMDS = {"recommend", "recommend me", "recommendation", "suggest",
                  "suggest me", "suggestion", "what should i watch",
                  "what to watch", "for me", "แนะนำ", "แนะนำหน่อย", "แนะนำหนัง"}
PROFILE_CMDS = {"profile", "my list", "my likes", "my movies", "me",
                "โปรไฟล์", "ประวัติ"}
RESET_CMDS = {"reset", "clear", "forget", "forget me", "start over",
              "ล้าง", "ล้างประวัติ"}
# Longer phrasings first so "i like" wins over "like".
LIKE_PREFIXES = sorted(
    ["i really like ", "i like ", "i love ", "like ", "love ", "add ",
     "favourite ", "favorite ", "fav ", "ชอบ "], key=len, reverse=True)
DISLIKE_PREFIXES = sorted(
    ["i don't like ", "i dont like ", "i really don't like ", "i dislike ",
     "dislike ", "i hate ", "hate ", "remove ", "ไม่ชอบ "], key=len, reverse=True)
WATCHED_PREFIXES = sorted(
    ["i have watched ", "i've watched ", "i watched ", "i have seen ",
     "i've seen ", "already watched ", "already seen ", "watched ", "seen ",
     "ดูเรื่อง ", "ดูหนัง ", "ดูแล้ว "], key=len, reverse=True)
WATCHED_BARE = {"watched", "seen", "ดูแล้ว", "ดู"}
# Bare answers to a pending "did you like it?" question:
AFFIRM = {"like", "liked", "liked it", "loved it", "yes", "y", "👍", "ชอบ"}
NEG = {"dislike", "no", "n", "👎", "not for me", "didn't like", "hated it", "ไม่ชอบ"}
SKIP = {"skip", "not sure", "meh", "ข้าม", "เฉยๆ"}


def _genre_key(text: str) -> str:
    key = text.strip().lower().replace(" ", "").replace("-", "")
    return GENRE_ALIASES.get(key, key)


def _split_parts(text: str) -> list[str]:
    parts = re.split(r",|\band\b|&", text, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


def _numbered(items) -> str:
    return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))


def _match_prefix(low: str, original: str, prefixes) -> str | None:
    """If the message starts with a command prefix, return the movie part."""
    for p in prefixes:
        if low.startswith(p):
            return original[len(p):].strip()
    return None


def _match_watched(low: str, original: str) -> str | None:
    """Detect a 'watched X' message; return the movie part ('' if none), else None."""
    if low in WATCHED_BARE:
        return ""
    # Thai pattern: "ดู <movie> แล้ว"
    if low.startswith("ดู") and low.endswith("แล้ว"):
        return original[len("ดู"):-len("แล้ว")].strip()
    return _match_prefix(low, original, WATCHED_PREFIXES)


def genre_affinity(prefs: dict) -> dict:
    """How much the user likes each genre, learned from their liked/disliked movies.
    Liked movie -> +1 per genre; disliked -> -1 per genre."""
    aff: dict[str, int] = {}
    for title in prefs["liked"]:
        for g in recommender.movie_genres(title):
            aff[g] = aff.get(g, 0) + 1
    for title in prefs["disliked"]:
        for g in recommender.movie_genres(title):
            aff[g] = aff.get(g, 0) - 1
    for g in prefs.get("genres", []):        # genres the user asked for directly
        aff[g] = aff.get(g, 0) + 1
    return aff


def top_genres(prefs: dict, k: int = 3) -> list[str]:
    """The user's favourite genres (positive affinity only)."""
    aff = genre_affinity(prefs)
    ranked = sorted(aff.items(), key=lambda kv: kv[1], reverse=True)
    return [g for g, score in ranked if score > 0][:k]


def _blended_cf(prefs: dict, pool_n: int) -> list[str]:
    """Collaborative candidates re-ranked by the user's genre taste (titles, excl. seen)."""
    liked, disliked = prefs["liked"], prefs["disliked"]
    seen = set(liked) | set(disliked) | set(prefs["watched"])
    if not liked:
        return []

    candidates = collaborative.recommend_cf_scored(liked, disliked, n=pool_n)
    if not candidates:
        # Content fallback: similar to the movies they liked.
        idxs = [hit["index"] for t in liked if (hit := recommender.lookup_title(t))]
        base = recommender.recommend_for_indices(idxs, top_n=pool_n) if idxs else []
        return [t for t in base if t not in seen]

    aff = genre_affinity(prefs)
    max_cf = max(s for _, s in candidates) or 1.0
    max_aff = max((abs(v) for v in aff.values()), default=1) or 1
    blended = sorted(
        candidates,
        key=lambda ts: ts[1] / max_cf
        + 0.3 * (sum(aff.get(g, 0) for g in recommender.movie_genres(ts[0])) / max_aff),
        reverse=True,
    )
    return [t for t, _ in blended if t not in seen]


def personalized_pool(prefs: dict, pool_n: int = 60) -> list[str]:
    """
    Ranked candidate movies for a user. If the user has explicitly asked for
    genres, movies from those genres are interleaved in, so a typed genre really
    shows up in the recommendations (not just re-ranking the same CF pool).
    [] only when we know nothing about the user.
    """
    seen = set(prefs["liked"]) | set(prefs["disliked"]) | set(prefs["watched"])
    movie_driven = _blended_cf(prefs, pool_n)

    explicit = prefs.get("genres", [])
    if not explicit:
        return movie_driven

    gkeys = [g.lower().replace(" ", "") for g in explicit]
    genre_driven = [t for t in recommender.recommend_by_genres(gkeys, top_n=pool_n)
                    if t not in seen]

    # Interleave movie-taste picks with requested-genre picks so both show.
    out, i = [], 0
    while i < max(len(movie_driven), len(genre_driven)):
        if i < len(movie_driven) and movie_driven[i] not in out:
            out.append(movie_driven[i])
        if i < len(genre_driven) and genre_driven[i] not in out:
            out.append(genre_driven[i])
        i += 1
    return out


def recommend_for_user(user_id: str, n: int = 5):
    """Personalised recs. (None, prefs) only when we know nothing about the user."""
    prefs = preferences.get(user_id)
    pool = personalized_pool(prefs)
    return (pool[:n] or None), prefs


def recommend_genre(user_id: str, genre_keys: list[str], n: int = 5):
    """
    Personalised genre picks: movies in the requested genre(s), taken first from
    the user's personalized pool, then topped up with popular ones in that genre.
    Returns (recs, personalized?) — personalized is True if the profile was used.
    """
    prefs = preferences.get(user_id)
    seen = set(prefs["liked"]) | set(prefs["disliked"]) | set(prefs["watched"])

    def matches(title: str) -> bool:
        gs = {g.lower().replace(" ", "") for g in recommender.movie_genres(title)}
        return all(k in gs for k in genre_keys)

    picks = []
    for title in personalized_pool(prefs):        # personalized picks first
        if matches(title) and title not in picks:
            picks.append(title)
        if len(picks) >= n:
            break
    personalized = bool(prefs["liked"]) and len(picks) > 0

    if len(picks) < n:                            # top up with popular-in-genre
        for title in recommender.recommend_by_genres(genre_keys, top_n=n * 5):
            if title not in seen and title not in picks and matches(title):
                picks.append(title)
            if len(picks) >= n:
                break
    return picks[:n], personalized


def _do_recommend(user_id: str) -> str:
    recs, prefs = recommend_for_user(user_id)
    if recs is None:
        return ('🤔 I don\'t know your taste yet!\n'
                'Tell me a movie you like first — e.g. "like Inception" — '
                'then tap Recommend.')
    if not recs:
        return "😅 I need a little more to go on. Tell me another movie you like!"
    tg = top_genres(prefs)
    taste = f" — you seem to love {', '.join(tg)}" if tg else ""
    return f"🎯 Recommended for you{taste}:\n{_numbered(recs)}"


def _do_feedback(user_id: str, query: str, like: bool) -> str:
    if not query:
        return 'Which movie? Try e.g. "like Inception".'
    hit = recommender.lookup_title(query)
    if not hit:
        return f'😅 I couldn\'t find "{query}" in my database. Try another title.'
    if like:
        preferences.add_like(user_id, hit["title"])
        recs, _ = recommend_for_user(user_id)
        msg = f'👍 Got it — you like "{hit["title"]}".'
        if recs:
            msg += "\n\n🎯 You might also enjoy:\n" + _numbered(recs)
        else:
            msg += ' Tell me one more, then tap Recommend.'
        return msg
    preferences.add_dislike(user_id, hit["title"])
    return f'👎 Noted — you don\'t like "{hit["title"]}". I\'ll avoid similar picks.'


def build_reply(user_id: str, user_msg: str) -> str:
    text = user_msg.strip()
    if not text:
        return HELP
    low = text.lower()

    # Answer to a pending "did you like it?" question (after 'watched X').
    prefs = preferences.get(user_id)
    if prefs.get("pending"):
        pend = prefs["pending"]
        if low in AFFIRM:
            preferences.add_like(user_id, pend)
            recs, _ = recommend_for_user(user_id)
            msg = f'👍 Glad you liked "{pend}"!'
            if recs:
                msg += "\n\n🎯 More you might enjoy:\n" + _numbered(recs)
            return msg
        if low in NEG:
            preferences.add_dislike(user_id, pend)
            return f'👎 Noted — "{pend}" wasn\'t for you. I\'ll avoid similar picks.'
        if low in SKIP:
            preferences.clear_pending(user_id)
            return f'👌 Okay — "{pend}" stays marked as watched (no rating).'

    if low in GREETINGS:
        return HELP
    if low in RECOMMEND_CMDS:
        return _do_recommend(user_id)
    if low in RESET_CMDS:
        preferences.clear(user_id)
        return "🧹 Done — cleared your profile. Tell me a movie you like to start again!"
    if low in PROFILE_CMDS:
        prefs = preferences.get(user_id)
        if not (prefs["liked"] or prefs["disliked"] or prefs["genres"] or prefs["watched"]):
            return '📭 Nothing yet! Tell me a movie you like, e.g. "like Inception".'
        liked = ", ".join(prefs["liked"]) or "-"
        disliked = ", ".join(prefs["disliked"]) or "-"
        tg = top_genres(prefs)
        genre_line = f"\n🎭 Your top genres: {', '.join(tg)}" if tg else ""
        watched_n = len(prefs["watched"])
        watched_line = f"\n📺 Watched: {watched_n} movie(s)" if watched_n else ""
        return (f"📋 Your profile:\n👍 Likes: {liked}\n👎 Dislikes: {disliked}"
                f"{genre_line}{watched_line}")

    # Feedback (check dislike before like).
    q = _match_prefix(low, text, DISLIKE_PREFIXES)
    if q is not None:
        return _do_feedback(user_id, q, like=False)
    q = _match_prefix(low, text, LIKE_PREFIXES)
    if q is not None:
        return _do_feedback(user_id, q, like=True)

    # --- Command: watched X (mark seen, then ask if they liked it) ------
    q = _match_watched(low, text)
    if q is not None:
        if not q:
            return 'Which movie did you watch? e.g. "watched Inception".'
        hit = recommender.lookup_title(q)
        if not hit:
            return f'😅 I couldn\'t find "{q}" in my database. Try another title.'
        title = hit["title"]
        preferences.add_watched(user_id, title)
        preferences.set_pending(user_id, title)
        qr = QuickReply(items=[
            QuickReplyButton(action=MessageAction(label="👍 Liked it", text=f"like {title}")),
            QuickReplyButton(action=MessageAction(label="👎 Not for me", text=f"dislike {title}")),
            QuickReplyButton(action=MessageAction(label="⏭️ Skip", text="skip")),
        ])
        return (f'📺 Got it — "{title}" marked as watched (I won\'t recommend it again).\n'
                "Did you like it?", qr)

    # Otherwise: browse by genre(s) or look up similar movies.
    genres, titles, corrections = [], [], []
    for part in _split_parts(text):
        if _genre_key(part) in KNOWN_GENRES:
            genres.append(part)
            continue
        hit = recommender.lookup_title(part)
        if hit:
            titles.append(hit)
            if hit["corrected"]:
                corrections.append((part, hit["title"]))

    if genres and not titles:
        gkeys = [_genre_key(g) for g in genres]
        for k in gkeys:                       # remember the user likes this genre
            name = recommender.resolve_genre(k)
            if name:
                preferences.add_genre(user_id, name)
        recs, personalized = recommend_genre(user_id, gkeys)
        label = " + ".join(g.strip().title() for g in genres)
        if not recs:
            return f"😅 I couldn't find {label} movies. Try Action, Comedy, Drama, Horror, Romance..."
        head = f"🎯 {label} picks for you:" if personalized else f"🎬 Popular {label} movies:"
        return f"{head}\n{_numbered(recs)}"

    if titles:
        # Typing a movie name = an implicit "like" -> learn it, then recommend
        # for THIS user (personalised, and different for everyone).
        note = ""
        if corrections:
            note = "(did you mean: " + "; ".join(f"{o} -> {c}" for o, c in corrections) + ")\n"
        for t in titles:
            preferences.add_like(user_id, t["title"])
        recs, prefs = recommend_for_user(user_id)
        added = ", ".join(f'"{t["title"]}"' for t in titles)
        tg = top_genres(prefs)
        taste = f" (you seem to love {', '.join(tg)})" if tg else ""
        body = _numbered(recs) if recs else "Tell me one more movie you like!"
        return f"{note}👍 Added {added} to your likes.\n🎯 Based on your taste{taste}:\n{body}"

    # Didn't understand — guide the user.
    return (
        "🤔 I didn't quite get that. You can:\n"
        '• Say "like <movie>"  (e.g. like Inception)\n'
        '• Say "recommend"  for picks made for you\n'
        "• Type a movie name, or a genre like Action / Comedy\n"
        'Type "help" or use the buttons below anytime.'
    )


@app.route("/", methods=["GET"])
def home():
    return "Movie bot is running! 🎬"


@app.route("/webhook", methods=["POST"])
def webhook():
    signature = request.headers.get("X-Line-Signature", "")
    body = request.get_data(as_text=True)
    try:
        handler.handle(body, signature)
    except InvalidSignatureError:
        abort(400)
    return "OK"


@handler.add(MessageEvent, message=TextMessage)
def handle_message(event):
    user_id = getattr(event.source, "user_id", None) or "anonymous"
    result = build_reply(user_id, event.message.text)
    # A reply may be plain text, or (text, custom_quick_reply).
    if isinstance(result, tuple):
        reply_text, quick_reply = result
    else:
        reply_text, quick_reply = result, QUICK_REPLY
    line_bot_api.reply_message(
        event.reply_token,
        TextSendMessage(text=reply_text, quick_reply=quick_reply),
    )


if __name__ == "__main__":
    print("Loading models (content + collaborative)...")
    recommender.list_genres()     # build the content model
    collaborative._load()         # load the trained CF table
    # NOTE: port 5001, not 5000 — macOS reserves 5000 for AirPlay Receiver.
    print("Ready! Starting server on http://localhost:5001")
    app.run(port=5001)
