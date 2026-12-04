"""App features built on top of the recommender: several-movie and personal
recommendations, filters, and a saved profile of ratings and a watchlist.

Scoring is left to engine.HybridRecommender: this module only passes it
liked/disliked movies and a mask of allowed rows, then applies the one filter
that needs the network (streaming) to what comes back. Kept free of Streamlit
so it can be tested.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from recommender import ROOT

PROFILE_PATH = Path(os.getenv("PROFILE_PATH", ROOT / "data" / "user_profile.json"))

# Streaming checks need one network lookup per movie, so cap them.
MAX_STREAMING_CHECKS = 200


# --------------------------------------------------------------------------- #
# Taking the top results, with the streaming filter applied
# --------------------------------------------------------------------------- #
def take_top(fetch, top_n, streaming_check=None, providers=(), limit=None):
    """Call `fetch(n) -> rows in ranked order` and keep the first `top_n`.

    When streaming services are picked, rows are checked best first (in parallel
    chunks) and `fetch` is asked for more until enough stream, the candidates run
    out, or MAX_STREAMING_CHECKS lookups have been made.
    """
    if not providers or streaming_check is None:
        return fetch(top_n)
    n, results = max(top_n * 4, 40), {}  # row index -> streams on a picked service?
    prefetch = getattr(streaming_check, "prefetch", None)
    while True:
        asked = min(n, MAX_STREAMING_CHECKS)
        rows = fetch(asked)
        fresh = rows[~rows.index.isin(list(results))]
        for start in range(0, len(fresh), 40):
            chunk = fresh.iloc[start:start + 40]
            if prefetch:
                prefetch(chunk)  # look the chunk up in parallel
            for idx, row in chunk.iterrows():
                results[idx] = bool(streaming_check(row))
            # Rows keep the latest ranking; stop once the top_n streaming ones are known.
            ok = rows[[results.get(i, False) for i in rows.index]]
            if len(ok) >= top_n:
                return ok.iloc[:top_n]
        exhausted = len(rows) < asked or (limit is not None and len(rows) >= limit)
        if exhausted or asked >= MAX_STREAMING_CHECKS:
            return rows[[results.get(i, False) for i in rows.index]].iloc[:top_n]
        n *= 3


def recommend_for(rec, liked, disliked=(), filters=None, top_n=10, exclude=None,
                  streaming_check=None, diversity=0.3):
    """Recommendations from several liked (and optionally disliked) movies, filtered.

    `rec` is an engine.HybridRecommender. Returns rows with Score and Reason.
    """
    filters = filters or Filters()
    mask = filter_mask(rec.movies, filters)
    if exclude is not None:
        mask &= ~np.asarray(exclude)

    def fetch(n):
        return rec.recommend(list(liked), list(disliked), top_n=n, mask=mask, diversity=diversity)

    return take_top(fetch, top_n, streaming_check, filters.providers, limit=int(mask.sum()))


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
LANGUAGE_NAMES = {
    "en": "English", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian",
    "ja": "Japanese", "ko": "Korean", "zh": "Chinese (Mandarin)", "cn": "Chinese (Cantonese)",
    "hi": "Hindi", "pl": "Polish", "ru": "Russian", "pt": "Portuguese", "sv": "Swedish",
    "da": "Danish", "no": "Norwegian", "fi": "Finnish", "nl": "Dutch", "tr": "Turkish",
    "fa": "Persian", "ar": "Arabic", "th": "Thai", "ta": "Tamil", "te": "Telugu",
    "ml": "Malayalam", "id": "Indonesian", "cs": "Czech", "hu": "Hungarian", "el": "Greek",
    "he": "Hebrew", "uk": "Ukrainian", "ro": "Romanian", "is": "Icelandic", "tl": "Tagalog",
}


def language_name(code):
    return LANGUAGE_NAMES.get(code, code.upper() if code else "Unknown")


@dataclass
class Filters:
    years: tuple[int, int] | None = None
    genres: list[str] = field(default_factory=list)   # a movie must have all of them
    runtime: tuple[int, int] | None = None
    languages: list[str] = field(default_factory=list)  # ISO codes, any of them
    min_votes: int = 0
    providers: list[str] = field(default_factory=list)  # streaming services, any of them

    def describe(self):
        parts = []
        if self.years:
            parts.append(f"{self.years[0]}–{self.years[1]}")
        parts += self.genres
        if self.runtime:
            parts.append(f"{self.runtime[0]}–{self.runtime[1]} min")
        parts += [language_name(c) for c in self.languages]
        if self.providers:
            parts.append("on " + " or ".join(self.providers))
        return parts


def has_genre(genre_column, genre):
    return genre_column.str.contains(r"(?:^|, )" + re.escape(genre) + r"(?:,|$)", regex=True)


def filter_mask(movies, filters):
    """Rows that pass every filter except streaming, which needs a network lookup."""
    mask = pd.Series(True, index=movies.index)
    if filters.years:
        lo, hi = filters.years
        mask &= movies["Year"].between(lo, hi).fillna(False).astype(bool)
    for genre in filters.genres:
        mask &= has_genre(movies["Genre"], genre)
    if filters.runtime:
        lo, hi = filters.runtime
        mask &= movies["Runtime"].between(lo, hi).fillna(False).astype(bool)
    if filters.languages:
        mask &= movies["Language"].isin(filters.languages)
    if filters.min_votes:
        mask &= movies["Votes"].fillna(0) >= filters.min_votes
    return mask.to_numpy(copy=True)


def pick_top(movies, scores, filters=None, top_n=10, exclude=None, streaming_check=None):
    """The best-scoring rows that pass the filters, with a Score column."""
    filters = filters or Filters()
    ok = filter_mask(movies, filters) & np.isfinite(scores)
    if exclude is not None:
        ok &= ~np.asarray(exclude)
    order = np.flatnonzero(ok)
    order = order[np.argsort(-scores[order], kind="stable")]

    def fetch(n):
        top = order[:n]
        return movies.iloc[top].assign(Score=scores[top])

    return take_top(fetch, top_n, streaming_check, filters.providers, limit=len(order))


def quality_scores(movies):
    """0..1 from the vote-weighted rating, for ranking when there is no similarity."""
    rating = movies["Weighted_Rating"].to_numpy(dtype=float)
    span = np.nanmax(rating) - np.nanmin(rating) if len(rating) else 0
    return (rating - np.nanmin(rating)) / span if span else np.zeros(len(movies))


# --------------------------------------------------------------------------- #
# Profile: ratings and watchlist, saved to a local JSON file
# --------------------------------------------------------------------------- #
def movie_key(row):
    """A key that survives catalogue rebuilds: the TMDB id when there is one."""
    tmdb_id = row.get("TMDB_ID")
    if tmdb_id is not None and not pd.isna(tmdb_id):
        return f"tmdb:{int(tmdb_id)}"
    return f"label:{row['Label']}"


class Profile:
    """Star ratings (1-5) and a watchlist, keyed by movie_key().

    Each entry also keeps the title and year, so the file is readable and an
    entry can still be shown if the catalogue changes.
    """

    def __init__(self, path=PROFILE_PATH, text=None, on_save=None):
        """Saved to a JSON file at `path`, or, with on_save, kept in memory: it starts
        from `text` and every change calls on_save(json). The online app uses the
        second form to keep each visitor's profile in their own browser."""
        self.path = Path(path) if path is not None else None
        self.on_save = on_save
        self.lock = threading.Lock()
        self.ratings: dict[str, dict] = {}
        self.watchlist: dict[str, dict] = {}
        self.settings: dict = {}
        if self.path is not None and on_save is None:
            self.load()
        else:
            self.load_json(text)

    def load(self):
        try:
            text = self.path.read_text()
        except OSError:
            text = None
        self.load_json(text)

    def load_json(self, text):
        """Replace the profile with a saved one. Bad or empty text gives an empty profile."""
        try:
            data = json.loads(text) if text else {}
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        self.ratings = dict(data.get("ratings") or {})
        self.watchlist = dict(data.get("watchlist") or {})
        self.settings = dict(data.get("settings") or {})

    def to_json(self):
        return json.dumps({"version": 1, "ratings": self.ratings, "watchlist": self.watchlist,
                           "settings": self.settings},
                          indent=2, ensure_ascii=False)

    def save(self):
        if self.on_save is not None:
            self.on_save(self.to_json())
            return
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(self.to_json())
            tmp.replace(self.path)

    def import_json(self, text):
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Not a profile file")
        self.ratings.update(data.get("ratings") or {})
        self.watchlist.update(data.get("watchlist") or {})
        self.save()

    @staticmethod
    def _entry(row, **extra):
        year = None if pd.isna(row["Year"]) else int(row["Year"])
        return {"title": row["Title"], "year": year, "label": row["Label"], **extra}

    def set_setting(self, name, value):
        self.settings[name] = value
        self.save()

    def remove_rating(self, key):
        self.ratings.pop(key, None)
        self.save()

    def rating(self, row):
        entry = self.ratings.get(movie_key(row))
        return entry["stars"] if entry else None

    def rate(self, row, stars):
        key = movie_key(row)
        if stars:
            self.ratings[key] = self._entry(row, stars=int(stars))
        else:
            self.ratings.pop(key, None)
        self.save()

    def in_watchlist(self, row):
        return movie_key(row) in self.watchlist

    def toggle_watchlist(self, row):
        key = movie_key(row)
        if key in self.watchlist:
            del self.watchlist[key]
        else:
            self.watchlist[key] = self._entry(row)
        self.save()

    def _rows(self, entries, movies):
        """Map saved entries back to catalogue rows (by TMDB id, then by label)."""
        keys = movies.apply(movie_key, axis=1)
        by_key = pd.Series(movies.index, index=keys)
        by_key = by_key[~by_key.index.duplicated()]
        found = {}
        for key, entry in entries.items():
            if key in by_key.index:
                found[key] = by_key[key]
            elif entry.get("label") in set(movies["Label"]):
                found[key] = movies.index[movies["Label"] == entry["label"]][0]
        return found

    def rated_labels(self, movies):
        """Labels grouped as (loved, liked, disliked) by star rating. 3 stars is neutral."""
        rows = self._rows(self.ratings, movies)
        loved, liked, disliked = [], [], []
        for key, idx in rows.items():
            stars = self.ratings[key]["stars"]
            label = movies.at[idx, "Label"]
            if stars >= 5:
                loved.append(label)
            elif stars == 4:
                liked.append(label)
            elif stars <= 2:
                disliked.append(label)
        return loved, liked, disliked

    def rated_movies(self, movies):
        rows = self._rows(self.ratings, movies)
        out = movies.loc[list(rows.values())].copy()
        out["My_rating"] = [self.ratings[k]["stars"] for k in rows]
        return out.sort_values(["My_rating", "Title"], ascending=[False, True])

    def watchlist_movies(self, movies):
        rows = self._rows(self.watchlist, movies)
        return movies.loc[list(rows.values())]

    def seen_mask(self, movies):
        """Every rated movie, so personal picks don't suggest what you've already seen."""
        rows = self._rows(self.ratings, movies)
        mask = np.zeros(len(movies), dtype=bool)
        mask[movies.index.get_indexer(list(rows.values()))] = True
        return mask


def personal_recommendations(rec, profile, filters=None, top_n=10, streaming_check=None,
                             diversity=0.3):
    """Recommendations from everything the user has rated. Empty if nothing rated 4+.

    4 and 5 stars count as liked, 1 and 2 as disliked, 3 is neutral. Rated movies are left out.
    """
    loved, liked, disliked = profile.rated_labels(rec.movies)
    if not (loved or liked):
        return rec.movies.iloc[0:0].assign(Score=pd.Series(dtype=float))
    # Five-star films go first: the engine explains each pick by its closest liked movie.
    return recommend_for(rec, loved + liked, disliked, filters, top_n,
                         exclude=profile.seen_mask(rec.movies), streaming_check=streaming_check,
                         diversity=diversity)
