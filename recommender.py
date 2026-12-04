"""Data loading and recommendation logic, kept free of Streamlit so it can be tested."""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_PATH = "imdb_top_1000.csv"

# How much a movie's rating can lift its score. The boost multiplies content
# similarity, so a well-rated but unrelated film still scores near zero.
QUALITY_WEIGHT = 0.15

# Columns a movie needs to be recommended. Other columns (Gross, Certificate,
# Meta_score) are only displayed, so missing values there are fine.
REQUIRED_COLUMNS = ["Title", "Genre", "Overview", "Director", "IMDB_Rating"]
STAR_COLUMNS = ["Star1", "Star2", "Star3", "Star4"]


def _person_token(name):
    """Turn a name into one token, so "Tom Hanks" doesn't match every "Tom"."""
    if not isinstance(name, str):
        return ""
    return re.sub(r"[^\w]", "", name.lower())


def load_movies(path=DATA_PATH):
    df = pd.read_csv(path).rename(columns={"Series_Title": "Title"})
    df = df.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    df["Year"] = pd.to_numeric(df["Released_Year"], errors="coerce").astype("Int64")
    # A unique label for the picker: two films can share a title (e.g. Drishyam).
    year_text = df["Year"].astype("string").fillna("?")
    df["Label"] = df["Title"] + " (" + year_text + ")"
    dupes = df["Label"].duplicated(keep=False)
    df.loc[dupes, "Label"] = df.loc[dupes, "Label"] + " #" + (df.index[dupes] + 1).astype(str)
    return df


def build_features(movies):
    """Text for TF-IDF: genres (counted twice), plot, director and the top four stars."""
    people = movies[["Director"] + STAR_COLUMNS].apply(
        lambda row: " ".join(_person_token(n) for n in row), axis=1
    )
    genres = movies["Genre"].str.replace(",", " ", regex=False)
    return genres + " " + genres + " " + movies["Overview"] + " " + people


def build_model(movies):
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    tfidf = vectorizer.fit_transform(build_features(movies))
    rating = movies["IMDB_Rating"].to_numpy(dtype=float)
    span = rating.max() - rating.min()
    quality = (rating - rating.min()) / span if span else np.zeros_like(rating)
    return tfidf, quality


def recommend(movies, tfidf, quality, liked_labels, top_n=10, quality_weight=QUALITY_WEIGHT):
    """Rank movies by mean content similarity to the liked ones, lifted up to 15% by rating.

    Similarity is computed only for the liked rows, so no n x n matrix is stored.
    """
    label_to_index = pd.Series(movies.index, index=movies["Label"])
    liked = [int(label_to_index[l]) for l in liked_labels if l in label_to_index.index]
    if not liked:
        return movies.iloc[0:0].assign(Score=pd.Series(dtype=float))

    text_sim = linear_kernel(tfidf[liked], tfidf).mean(axis=0)
    score = text_sim * (1 - quality_weight + quality_weight * quality)
    score[liked] = -np.inf
    top = np.argsort(-score, kind="stable")[:top_n]
    return movies.iloc[top].assign(Score=score[top])


def all_genres(movies):
    return sorted(movies["Genre"].str.split(", ").explode().str.strip().unique())


def filter_and_sort(movies, genre, sort_by, page_size, page):
    """Return one page of movies and the page count (at least 1)."""
    if genre != "All":
        movies = movies[movies["Genre"].str.split(", ").apply(lambda g: genre in g)]
    movies = movies.sort_values(by=sort_by, ascending=False, na_position="last")
    total_pages = max(1, -(-len(movies) // page_size))
    page = min(max(page, 1), total_pages)
    start = (page - 1) * page_size
    return movies.iloc[start:start + page_size], total_pages, page
