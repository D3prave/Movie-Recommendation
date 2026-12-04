"""App features built on top of the recommender: several-movie and personal
recommendations, filters, and a saved profile of ratings and a watchlist.

Nothing here knows how the recommender scores movies. It only calls
`recommender.build_model()` and `recommender.recommend()` through
`score_all()`, so the scoring model can change underneath without touching
this module or the UI. Kept free of Streamlit so it can be tested.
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

import recommender

PROFILE_PATH = Path(os.getenv("PROFILE_PATH", recommender.ROOT / "data" / "user_profile.json"))

# How much each kind of signal counts in a personal recommendation.
LOVED_WEIGHT = 1.0      # 5 stars, or picked in the "movies you liked" box
LIKED_WEIGHT = 0.6      # 4 stars
DISLIKED_WEIGHT = 0.5   # 1-2 stars, or picked in the "steer away from" box


# --------------------------------------------------------------------------- #
# The one place that talks to the recommender
# --------------------------------------------------------------------------- #
def score_all(movies, model, labels):
    """Similarity of every movie to the given ones, as an array aligned with `movies`.

    The given movies themselves get NaN. Returns None if none of the labels exist.
    """
    labels = [l for l in labels if l]
    if not labels:
        return None
    recs = recommender.recommend(movies, *model, labels, top_n=len(movies))
    if recs.empty:
        return None
    scores = np.full(len(movies), np.nan)
    scores[movies.index.get_indexer(recs.index)] = recs["Score"].to_numpy(dtype=float)
    return scores


def _normalise(scores):
    """Scale to 0..1 by the best match, so each set of movies counts on the same scale."""
    finite = scores[np.isfinite(scores)]
    top = finite.max() if len(finite) else 0
    return np.clip(scores / top, 0, 1) if top > 0 else np.zeros_like(scores)


def combined_scores(movies, model, loved=(), liked=(), disliked=()):
    """Blend similarity to several sets of movies: positive sets add, disliked subtracts.

    Returns (scores, seen) where seen marks every input movie, so callers can drop them.
    Scores are NaN for seen movies. Returns (None, seen) if there is no positive signal.
    """
    seen = movies["Label"].isin(set(loved) | set(liked) | set(disliked)).to_numpy()
    total = np.zeros(len(movies))
    weight = 0.0
    for labels, w in ((loved, LOVED_WEIGHT), (liked, LIKED_WEIGHT)):
        s = score_all(movies, model, list(labels))
        if s is not None:
            total += w * np.nan_to_num(_normalise(s))
            weight += w
    if not weight:
        return None, seen
    total /= weight
    s = score_all(movies, model, list(disliked))
    if s is not None:
        total -= DISLIKED_WEIGHT * np.nan_to_num(_normalise(s))
    total[seen] = np.nan
    return total, seen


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
    return mask.to_numpy()


def pick_top(movies, scores, filters=None, top_n=10, exclude=None,
             streaming_check=None, max_checks=200):
    """The best-scoring rows that pass the filters, with a Score column.

    `streaming_check(row) -> bool` is only called, best first, when filters
    name streaming services, and at most `max_checks` times.
    """
    filters = filters or Filters()
    ok = filter_mask(movies, filters) & np.isfinite(scores)
    if exclude is not None:
        ok &= ~np.asarray(exclude)
    order = np.flatnonzero(ok)
    order = order[np.argsort(-scores[order], kind="stable")]
    if filters.providers and streaming_check is not None:
        kept = []
        prefetch = getattr(streaming_check, "prefetch", None)
        for start in range(0, min(len(order), max_checks), 40):
            chunk = order[start:start + 40]
            rows = movies.iloc[chunk]
            if prefetch:
                prefetch(rows)  # look the chunk up in parallel
            kept += [pos for pos, (_, row) in zip(chunk, rows.iterrows(), strict=True) if streaming_check(row)]
            if len(kept) >= top_n:
                break
        order = np.array(kept, dtype=int)
    top = order[:top_n]
    return movies.iloc[top].assign(Score=scores[top])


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

    def __init__(self, path=PROFILE_PATH):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.ratings: dict[str, dict] = {}
        self.watchlist: dict[str, dict] = {}
        self.settings: dict = {}
        self.load()

    def load(self):
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            data = {}
        self.ratings = dict(data.get("ratings") or {})
        self.watchlist = dict(data.get("watchlist") or {})
        self.settings = dict(data.get("settings") or {})

    def to_json(self):
        return json.dumps({"version": 1, "ratings": self.ratings, "watchlist": self.watchlist,
                           "settings": self.settings},
                          indent=2, ensure_ascii=False)

    def save(self):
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


def personal_recommendations(movies, model, profile, filters=None, top_n=10, streaming_check=None):
    """Recommendations from everything the user has rated. Empty if nothing rated 4+."""
    loved, liked, disliked = profile.rated_labels(movies)
    scores, _ = combined_scores(movies, model, loved, liked, disliked)
    if scores is None:
        return movies.iloc[0:0].assign(Score=pd.Series(dtype=float))
    return pick_top(movies, scores, filters, top_n, exclude=profile.seen_mask(movies),
                    streaming_check=streaming_check)
