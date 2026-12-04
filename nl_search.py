"""Natural-language movie search, such as "slow-burn sci-fi like Arrival".

A query is parsed into parts the app already understands:

* "like Arrival", "similar to Heat and Ronin"  -> seed movies (recommender similarity)
* "sci-fi", "horror comedy"                     -> genre filters
* "90s", "after 2010", "recent", "classic"      -> year range
* "short", "under 2 hours", "epic"              -> runtime range
* "korean", "french", "foreign"                 -> language filter
* everything else ("slow-burn", "heist on a train") -> free-text match on plot and keywords

Rule-based and local: no API key or model download needed. Kept free of
Streamlit so it can be tested.
"""

from __future__ import annotations

import datetime as dt
import difflib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import features
from features import Filters

THIS_YEAR = dt.date.today().year

GENRE_ALIASES = {
    "sci-fi": "Science Fiction", "scifi": "Science Fiction", "sci fi": "Science Fiction",
    "science fiction": "Science Fiction", "space": "Science Fiction",
    "action": "Action", "adventure": "Adventure", "animated": "Animation",
    "animation": "Animation", "cartoon": "Animation", "anime": "Animation",
    "comedy": "Comedy", "comedies": "Comedy", "funny": "Comedy", "rom-com": "Romance",
    "romcom": "Romance", "crime": "Crime", "documentary": "Documentary",
    "documentaries": "Documentary", "drama": "Drama", "dramas": "Drama", "family": "Family",
    "kids": "Family", "fantasy": "Fantasy", "historical": "History", "history": "History",
    "period": "History", "horror": "Horror", "scary": "Horror", "musical": "Music",
    "music": "Music", "mystery": "Mystery", "whodunit": "Mystery", "romance": "Romance",
    "romantic": "Romance", "love story": "Romance", "thriller": "Thriller",
    "thrillers": "Thriller", "suspense": "Thriller", "war": "War", "western": "Western",
    "westerns": "Western", "biopic": "History", "superhero": "Action",
}
# Other names a catalogue may use for the same genre (the IMDb fallback says "Sci-Fi").
GENRE_SYNONYMS = {"Science Fiction": ["Sci-Fi"], "Music": ["Musical"], "History": ["Biography"]}
# "rom-com" is also a comedy.
GENRE_EXTRA = {"rom-com": ["Comedy"], "romcom": ["Comedy"], "superhero": ["Science Fiction"]}

# Mood words rarely appear in plots, so expand them into words that do.
MOOD_EXPANSIONS = {
    "slow-burn": "slow burn atmospheric tension psychological contemplative haunting quiet",
    "slow burn": "slow burn atmospheric tension psychological contemplative haunting quiet",
    "feel-good": "heartwarming uplifting friendship hope joy family warm",
    "feel good": "heartwarming uplifting friendship hope joy family warm",
    "heartwarming": "heartwarming uplifting friendship hope warm",
    "mind-bending": "twist reality dream memory time loop nonlinear mind bending puzzle",
    "mind bending": "twist reality dream memory time loop nonlinear mind bending puzzle",
    "twisty": "twist plot twist mystery unreliable narrator",
    "dark": "dark bleak violent noir obsession despair",
    "gritty": "gritty violent crime corruption street",
    "cozy": "cozy small town friendship gentle charming",
    "cosy": "cozy small town friendship gentle charming",
    "epic": "epic battle kingdom journey empire war",
    "cerebral": "philosophical intelligent existential consciousness",
    "true story": "based on true story biography real events",
    "based on a true story": "based on true story biography real events",
    "dystopian": "dystopia totalitarian future society rebellion",
    "post-apocalyptic": "post apocalyptic survival wasteland end of the world",
    "time travel": "time travel time machine past future paradox",
    "heist": "heist robbery thief bank vault",
    "coming of age": "coming of age teenager adolescence growing up school",
    "coming-of-age": "coming of age teenager adolescence growing up school",
}

LANGUAGE_WORDS = {
    "english": "en", "french": "fr", "spanish": "es", "german": "de", "italian": "it",
    "japanese": "ja", "korean": "ko", "chinese": "zh", "mandarin": "zh", "cantonese": "cn",
    "hong kong": "cn", "hindi": "hi", "bollywood": "hi", "polish": "pl", "russian": "ru",
    "portuguese": "pt", "brazilian": "pt", "swedish": "sv", "danish": "da",
    "norwegian": "no", "finnish": "fi", "dutch": "nl", "turkish": "tr", "iranian": "fa",
    "persian": "fa", "thai": "th", "tamil": "ta", "telugu": "te", "czech": "cs",
    "greek": "el", "hungarian": "hu", "indonesian": "id", "arabic": "ar",
}

FILLER = {"movie", "movies", "film", "films", "something", "want", "watch", "show", "me",
          "find", "good", "great", "best", "recommend", "please", "looking", "kind", "sort",
          "type", "one", "ones", "really", "very", "some", "set", "made", "lot", "bit"}

SEED_PATTERN = re.compile(
    r"\b(?:like|similar to|in the vein of|in the style of|reminiscent of|such as|same vibe as)\s+"
    r"(?P<titles>.+?)(?=\s+(?:but|except|with|without|from|in the|set in|that|which|only|"
    r"made|released|under|over|after|before|between)\b|[.;!?]|$)",
    re.IGNORECASE,
)


@dataclass
class ParsedQuery:
    text: str
    seeds: list[str] = field(default_factory=list)          # catalogue labels
    unmatched_seeds: list[str] = field(default_factory=list)
    filters: Filters = field(default_factory=Filters)
    moods: list[str] = field(default_factory=list)
    free_text: str = ""
    query_text: str = ""  # free text plus mood expansions, for the text index
    notes: list[str] = field(default_factory=list)  # things the search couldn't use

    def describe(self):
        parts = [f"like {', '.join(s.split(' #')[0] for s in self.seeds)}"] if self.seeds else []
        parts += self.filters.describe()
        parts += self.moods
        if self.free_text:
            parts.append(f'"{self.free_text}"')
        return parts


def _take(pattern, text, flags=re.IGNORECASE):
    """Find a pattern, return (match, text with the match blanked out)."""
    m = re.search(pattern, text, flags)
    if not m:
        return None, text
    return m, text[:m.start()] + " " + text[m.end():]


def match_titles(fragment, movies, title_index=None):
    """Map "Arrival and Blade Runner 2049" to catalogue labels (most-voted match wins)."""
    title_index = title_index if title_index is not None else build_title_index(movies)
    labels, unmatched = [], []
    pieces = [p.strip(" '\"") for p in re.split(r",|\band\b|\bor\b|&|/", fragment) if p.strip(" '\"")]
    # "Pride and Prejudice" contains "and": try the whole fragment first.
    whole = fragment.strip(" '\"").lower()
    if whole in title_index:
        return [title_index[whole]], []
    for piece in pieces:
        key = piece.lower()
        key = re.sub(r"^the\s+", "", key) if key not in title_index else key
        label = title_index.get(key) or title_index.get("the " + key)
        if label is None:
            close = difflib.get_close_matches(key, title_index.keys(), n=1, cutoff=0.82)
            label = title_index[close[0]] if close else None
        (labels if label else unmatched).append(label or piece)
    return labels, unmatched


def build_title_index(movies):
    """Lower-case title -> label of its most-voted movie."""
    ordered = movies.sort_values("Votes", ascending=False, na_position="last")
    index = {}
    for title, label in zip(ordered["Title"].str.lower(), ordered["Label"], strict=True):
        index.setdefault(title, label)
    return index


def parse_query(text, movies, title_index=None):
    q = ParsedQuery(text=text)
    rest = " " + text.strip() + " "

    # Seed movies first, so a title like "The French Connection" isn't read as French.
    m, rest = _take(SEED_PATTERN.pattern, rest)
    if m:
        q.seeds, q.unmatched_seeds = match_titles(m.group("titles"), movies, title_index)
    lower = rest.lower()

    # Years.
    years = None
    m, lower = _take(r"\bbetween\s+(\d{4})\s+(?:and|-)\s+(\d{4})\b", lower)
    if m:
        years = (int(m.group(1)), int(m.group(2)))
    for pattern, make in (
        (r"\b(?:from\s+the\s+|the\s+)?(?:19)?([2-9])0'?s\b",
         lambda m: (1900 + 10 * int(m.group(1)), 1909 + 10 * int(m.group(1)))),
        (r"\b(?:from\s+the\s+|the\s+)?20([0-2])0'?s\b",
         lambda m: (2000 + 10 * int(m.group(1)), 2009 + 10 * int(m.group(1)))),
        (r"\b(?:after|since|newer than|post)\s+(\d{4})\b", lambda m: (int(m.group(1)), THIS_YEAR)),
        (r"\b(?:before|older than|pre)\s+(\d{4})\b", lambda m: (1870, int(m.group(1)) - 1)),
        (r"\b(?:from|in|released in|made in)\s+(\d{4})\b", lambda m: (int(m.group(1)),) * 2),
        (r"\b(?:recent|newest|latest)\b", lambda m: (THIS_YEAR - 6, THIS_YEAR)),
        (r"\b(?:classic|vintage|golden age)\b", lambda m: (1870, 1979)),
    ):
        if years:
            break
        m, lower = _take(pattern, lower)
        if m:
            years = make(m)
    q.filters.years = years

    # Runtime.
    runtime = None
    m, lower = _take(r"\b(?:under|less than|shorter than|max(?:imum)?)\s+(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m)\b", lower)
    if m:
        n = float(m.group(1)) * (60 if m.group(2).startswith("h") else 1)
        runtime = (0, int(n))
    if not runtime:
        m, lower = _take(r"\b(?:over|more than|longer than)\s+(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m)\b", lower)
        if m:
            n = float(m.group(1)) * (60 if m.group(2).startswith("h") else 1)
            runtime = (int(n), 1000)
    if not runtime:
        m, lower = _take(r"\b(?:short|quick)\b", lower)
        if m:
            runtime = (0, 100)
    if not runtime:
        m, lower = _take(r"\b(?:long|lengthy)\b", lower)
        if m:
            runtime = (150, 1000)
    q.filters.runtime = runtime

    # Language.
    m, lower = _take(r"\b(?:foreign|foreign-language|non-english|international)\b", lower)
    if m:
        q.filters.languages = [c for c in features.LANGUAGE_NAMES if c != "en"]
    for word, code in sorted(LANGUAGE_WORDS.items(), key=lambda kv: -len(kv[0])):
        m, lower = _take(r"\b" + re.escape(word) + r"\b", lower)
        if m and code not in q.filters.languages:
            if len(q.filters.languages) > 20:  # "foreign" + a language: keep just the language
                q.filters.languages = []
            q.filters.languages.append(code)

    # Moods: expand into plot words, and keep the phrase for the summary.
    expansions = []
    for phrase, words in sorted(MOOD_EXPANSIONS.items(), key=lambda kv: -len(kv[0])):
        m, lower = _take(r"\b" + re.escape(phrase) + r"\b", lower)
        if m:
            q.moods.append(phrase)
            expansions.append(words)

    # Genres (after moods, so "epic" is a mood and not an alias).
    known = set(features.recommender.all_genres(movies))
    genres = []
    for alias, genre in sorted(GENRE_ALIASES.items(), key=lambda kv: -len(kv[0])):
        m, lower = _take(r"\b" + re.escape(alias) + r"\b", lower)
        if m:
            for g in [genre] + GENRE_EXTRA.get(alias, []):
                name = next((n for n in [g] + GENRE_SYNONYMS.get(g, []) if n in known), None)
                if name and name not in genres:
                    genres.append(name)
    q.filters.genres = genres

    words = [w for w in re.findall(r"[a-z0-9'-]+", lower)
             if w not in ENGLISH_STOP_WORDS and w not in FILLER and len(w) > 1]
    q.free_text = " ".join(words)
    q.query_text = " ".join([q.free_text] + expansions).strip()
    return q


class TextIndex:
    """TF-IDF over title, plot, tagline-like keywords and genres, for free-text queries.

    Separate from the recommender's own model on purpose: it only answers
    "which plots match these words". If the recommender gains a query encoder,
    `search()` can use that instead.
    """

    def __init__(self, movies):
        keywords = movies["Keywords"].fillna("").str.replace(",", " ", regex=False)
        docs = (movies["Title"] + " " + movies["Overview"].fillna("") + " " + keywords + " "
                + keywords + " " + movies["Genre"].str.replace(",", " ", regex=False))
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True,
                                          ngram_range=(1, 2), min_df=1 if len(movies) < 5000 else 2,
                                          dtype=np.float32)
        self.matrix = self.vectorizer.fit_transform(docs)

    def scores(self, text):
        if not text.strip():
            return None
        vec = self.vectorizer.transform([text])
        if vec.nnz == 0:
            return None
        return np.asarray(linear_kernel(vec, self.matrix)).ravel()


def search(movies, model, text_index, query, top_n=10, streaming_check=None, extra_filters=None,
           title_index=None):
    """Run a natural-language query. Returns (results, parsed_query)."""
    q = parse_query(query, movies, title_index) if isinstance(query, str) else query
    filters = q.filters
    if q.unmatched_seeds:
        q.notes.append("Couldn't find " + ", ".join(f'"{t}"' for t in q.unmatched_seeds)
                       + " in the catalogue.")
    if filters.languages and not movies["Language"].astype(bool).any():
        q.notes.append("This catalogue has no language data, so the language was ignored. "
                       "Build the TMDB catalogue to filter by language.")
        filters.languages = []
    if extra_filters is not None:  # e.g. streaming services picked in the UI
        filters.providers = extra_filters.providers or filters.providers
        filters.min_votes = max(filters.min_votes, extra_filters.min_votes)

    parts, weights = [], []
    seed_scores = features.score_all(movies, model, q.seeds) if q.seeds else None
    if seed_scores is not None:
        parts.append(np.nan_to_num(features._normalise(seed_scores)))
        weights.append(0.65)
    text_scores = text_index.scores(q.query_text)
    if text_scores is None and q.free_text:
        q.notes.append(f'No plots mention "{q.free_text}".')
    if text_scores is not None:
        parts.append(features._normalise(text_scores))
        weights.append(0.35 if parts[:-1] else 1.0)

    quality = features.quality_scores(movies)
    if parts:
        score = sum(w * p for w, p in zip(weights, parts, strict=True)) / sum(weights)
        # A rating lift, and a small push towards films people have heard of,
        # so a text match doesn't surface a 100-vote obscurity first.
        votes = np.log1p(movies["Votes"].astype(float).fillna(0).to_numpy())
        known = votes / votes.max() if votes.max() > 0 else 0
        score = score * (0.75 + 0.15 * quality + 0.10 * known)
    else:
        score = quality.copy()  # filters only: best rated first
        if not filters.min_votes:
            filters.min_votes = int(np.quantile(movies["Votes"].fillna(0), 0.5))
    exclude = movies["Label"].isin(q.seeds).to_numpy()

    results = features.pick_top(movies, score, filters, top_n, exclude=exclude,
                                streaming_check=streaming_check)
    if len(results) < top_n and len(filters.genres) > 1:
        # All the genres together were too strict: accept any of them.
        loose = Filters(**{**filters.__dict__, "genres": []})
        any_genre = np.zeros(len(movies), dtype=bool)
        for g in filters.genres:
            any_genre |= features.has_genre(movies["Genre"], g).to_numpy()
        more = features.pick_top(movies, np.where(any_genre, score, np.nan), loose, top_n,
                                 exclude=exclude | movies.index.isin(results.index),
                                 streaming_check=streaming_check)
        results = pd.concat([results, more.iloc[: top_n - len(results)]])
    return results, q
