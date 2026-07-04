"""
preferences.py — Remember each user's likes / dislikes / watched movies.

Each LINE user gets their own JSON file under user_data/, keyed by LINE userId.
This is the memory that makes the bot personal.

Fields:
  liked / disliked : movies the user rated (drive recommendations)
  watched          : movies the user has seen (never recommend these again;
                     liked+disliked are always added here too)
  pending          : a movie the user just said they watched, waiting for a
                     "did you like it?" answer (or None)
"""

import json
import os

DIR = "user_data"


def _path(user_id: str) -> str:
    safe = "".join(c for c in user_id if c.isalnum() or c in "-_")
    return os.path.join(DIR, f"{safe}.json")


def get(user_id: str) -> dict:
    """Return the user's profile (with all fields defaulted)."""
    try:
        with open(_path(user_id), encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = {}
    data.setdefault("liked", [])
    data.setdefault("disliked", [])
    data.setdefault("watched", [])
    data.setdefault("genres", [])      # genres the user has shown interest in
    data.setdefault("pending", None)
    return data


def _save(user_id: str, data: dict) -> None:
    os.makedirs(DIR, exist_ok=True)
    with open(_path(user_id), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _add(lst: list, item: str) -> None:
    if item not in lst:
        lst.append(item)


def add_like(user_id: str, title: str) -> dict:
    data = get(user_id)
    if title in data["disliked"]:
        data["disliked"].remove(title)
    _add(data["liked"], title)
    _add(data["watched"], title)          # liking implies you watched it
    if data.get("pending") == title:
        data["pending"] = None
    _save(user_id, data)
    return data


def add_dislike(user_id: str, title: str) -> dict:
    data = get(user_id)
    if title in data["liked"]:
        data["liked"].remove(title)
    _add(data["disliked"], title)
    _add(data["watched"], title)
    if data.get("pending") == title:
        data["pending"] = None
    _save(user_id, data)
    return data


def add_watched(user_id: str, title: str) -> dict:
    data = get(user_id)
    _add(data["watched"], title)
    _save(user_id, data)
    return data


def add_genre(user_id: str, genre_name: str) -> dict:
    """Record that the user is interested in a genre (by display name)."""
    data = get(user_id)
    _add(data["genres"], genre_name)
    _save(user_id, data)
    return data


def set_pending(user_id: str, title: str) -> dict:
    data = get(user_id)
    data["pending"] = title
    _save(user_id, data)
    return data


def clear_pending(user_id: str) -> dict:
    data = get(user_id)
    data["pending"] = None
    _save(user_id, data)
    return data


def clear(user_id: str) -> None:
    try:
        os.remove(_path(user_id))
    except FileNotFoundError:
        pass
