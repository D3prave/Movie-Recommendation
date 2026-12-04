"""Data loading and recommendation logic, kept free of Streamlit so it can be tested.

Two catalogues are supported and mapped to the same columns:

* data/movies.parquet, built from TMDB by scripts/build_catalogue.py
  (tens of thousands of movies). Used when present.
* imdb_top_1000.csv, the original 1,000-movie dataset. The fallback.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parent
CATALOGUE_PATH = ROOT / "data" / "movies.parquet"
LEGACY_PATH = ROOT / "imdb_top_1000.csv"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w342"

# How much a movie's rating can lift its score. The boost multiplies content
# similarity, so a well-rated but unrelated film still scores near zero.
QUALITY_WEIGHT = 0.15

# Columns every catalogue is mapped to. Meta_score and Keywords may be empty.
COLUMNS = [
    "Title", "Year", "Label", "Genre", "Overview", "Director", "Stars", "Keywords",
    "Rating", "Votes", "Meta_score", "Popularity", "Poster_URL",
    "TMDB_ID", "Runtime", "Language",
]


def _person_token(name):
    """Turn a name into one token, so "Tom Hanks" doesn't match every "Tom"."""
    if not isinstance(name, str):
        return ""
    return re.sub(r"[^\w]", "", name.lower())


def _add_labels(df):
    """A unique label for the picker: two films can share a title (e.g. Drishyam)."""
    year_text = df["Year"].astype("string").fillna("?")
    df["Label"] = df["Title"] + " (" + year_text + ")"
    dupes = df["Label"].duplicated(keep=False)
    df.loc[dupes, "Label"] = df.loc[dupes, "Label"] + " #" + (df.index[dupes] + 1).astype(str)
    return df


def load_legacy(path=LEGACY_PATH):
    raw = pd.read_csv(path)
    raw = raw.dropna(subset=["Series_Title", "Genre", "Overview", "Director", "IMDB_Rating"])
    df = pd.DataFrame({
        "Title": raw["Series_Title"],
        "Year": pd.to_numeric(raw["Released_Year"], errors="coerce").astype("Int64"),
        "Genre": raw["Genre"],
        "Overview": raw["Overview"],
        "Director": raw["Director"],
        "Stars": raw[["Star1", "Star2", "Star3", "Star4"]].apply(
            lambda r: ", ".join(n for n in r if isinstance(n, str)), axis=1),
        "Keywords": "",
        "Rating": raw["IMDB_Rating"].astype(float),
        "Votes": raw["No_of_Votes"].astype("Int64"),
        "Meta_score": raw["Meta_score"].astype(float),
        "Popularity": raw["No_of_Votes"].astype(float),
        "Poster_URL": raw["Poster_Link"],
        "TMDB_ID": pd.array([pd.NA] * len(raw), dtype="Int64"),
        "Runtime": pd.to_numeric(raw["Runtime"].astype(str).str.extract(r"(\d+)")[0],
                                 errors="coerce").astype("Int64"),
        "Language": "",
    }).reset_index(drop=True)
    return _add_labels(df)[COLUMNS]


def load_catalogue(path=CATALOGUE_PATH):
    raw = pd.read_parquet(path)
    raw = raw[(raw["title"] != "") & (raw["genres"] != "") & (raw["overview"] != "")]

    def joined(col):
        return raw[col].fillna("").str.replace("|", ", ", regex=False)

    df = pd.DataFrame({
        "Title": raw["title"],
        "Year": raw["year"].astype("Int64"),
        "Genre": joined("genres"),
        "Overview": raw["overview"],
        "Director": joined("director"),
        "Stars": joined("cast"),
        "Keywords": joined("keywords"),
        "Rating": raw["vote_average"].astype(float),
        "Votes": raw["vote_count"].astype("Int64"),
        "Meta_score": np.nan,
        "Popularity": raw["popularity"].astype(float),
        "Poster_URL": np.where(raw["poster_path"] != "",
                               TMDB_IMAGE_BASE_URL + raw["poster_path"], None),
        "TMDB_ID": raw["tmdb_id"].astype("Int64"),
        "Runtime": raw["runtime"].astype("Int64"),
        "Language": raw["original_language"].fillna(""),
    }).reset_index(drop=True)
    return _add_labels(df)[COLUMNS]


def load_movies(path=None):
    """Load the TMDB catalogue if it has been built, else the IMDb top 1000."""
    if path is None:
        path = CATALOGUE_PATH if CATALOGUE_PATH.exists() else LEGACY_PATH
    path = Path(path)
    movies = load_catalogue(path) if path.suffix == ".parquet" else load_legacy(path)
    movies["Weighted_Rating"] = weighted_rating(movies)
    return movies


def weighted_rating(movies, prior_quantile=0.6):
    """IMDb-style Bayesian rating, so a 9.0 from 120 votes doesn't outrank a 8.6 from 2M.

    Each rating is pulled towards the catalogue mean by `m` phantom votes, where
    `m` is the vote count at `prior_quantile`.
    """
    votes = movies["Votes"].astype(float).fillna(0).to_numpy()
    rating = movies["Rating"].astype(float).fillna(0).to_numpy()
    m = np.quantile(votes, prior_quantile) if len(votes) else 0.0
    if m <= 0:
        return rating
    mean = np.average(rating, weights=votes) if votes.sum() else rating.mean()
    return (votes * rating + m * mean) / (votes + m)


def build_features(movies):
    """Text for TF-IDF: genres (counted twice), keywords, plot, director and top four stars."""
    def people(names, limit):
        return names.fillna("").map(
            lambda s: " ".join(_person_token(n) for n in s.split(", ")[:limit] if n))

    genres = movies["Genre"].str.replace(",", " ", regex=False)
    keywords = movies["Keywords"].fillna("").map(
        lambda s: " ".join("kw_" + _person_token(k) for k in s.split(", ") if k))
    return (genres + " " + genres + " " + keywords + " " + movies["Overview"] + " "
            + people(movies["Director"], 2) + " " + people(movies["Stars"], 4))


def fit_tfidf(movies):
    """Fit the TF-IDF model. Returns (vectorizer, matrix); rows are L2-normalised."""
    # min_df=2 drops one-off tokens (typos, unique names): smaller matrix, same rankings.
    min_df = 2 if len(movies) > 5000 else 1
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=min_df,
                                 dtype=np.float32)
    return vectorizer, vectorizer.fit_transform(build_features(movies))


def quality_scores(movies):
    """Weighted rating rescaled to 0..1."""
    rating = movies["Weighted_Rating"].to_numpy(dtype=float)
    span = rating.max() - rating.min()
    return (rating - rating.min()) / span if span else np.zeros_like(rating)


def build_model(movies):
    _, tfidf = fit_tfidf(movies)
    return tfidf, quality_scores(movies)


def recommend(movies, tfidf, quality, liked_labels, top_n=10, quality_weight=QUALITY_WEIGHT):
    """Rank movies by mean content similarity to the liked ones, lifted up to 15% by rating.

    Similarity is computed only for the liked rows, so no n x n matrix is stored.
    """
    label_to_index = pd.Series(movies.index, index=movies["Label"])
    liked = [int(label_to_index[l]) for l in liked_labels if l in label_to_index.index]
    if not liked:
        return movies.iloc[0:0].assign(Score=pd.Series(dtype=float))

    text_sim = np.asarray(linear_kernel(tfidf[liked], tfidf).mean(axis=0)).ravel()
    score = text_sim * (1 - quality_weight + quality_weight * quality)
    score[liked] = -np.inf
    top_n = min(top_n, len(score) - len(liked))
    candidates = np.argpartition(-score, top_n - 1)[:top_n] if top_n > 0 else np.array([], int)
    top = candidates[np.argsort(-score[candidates], kind="stable")]
    return movies.iloc[top].assign(Score=score[top])


def all_genres(movies):
    return sorted(g for g in movies["Genre"].str.split(", ").explode().str.strip().unique() if g)


def filter_and_sort(movies, genre, sort_by, page_size, page, min_votes=0):
    """Return one page of movies and the page count (at least 1)."""
    if genre != "All":
        pattern = r"(?:^|, )" + re.escape(genre) + r"(?:,|$)"
        movies = movies[movies["Genre"].str.contains(pattern, regex=True)]
    if min_votes:
        movies = movies[movies["Votes"].fillna(0) >= min_votes]
    movies = movies.sort_values(by=sort_by, ascending=False, na_position="last")
    total_pages = max(1, -(-len(movies) // page_size))
    page = min(max(page, 1), total_pages)
    start = (page - 1) * page_size
    return movies.iloc[start:start + page_size], total_pages, page
