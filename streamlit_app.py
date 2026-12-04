import os

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

from engine import CF_PATH, HybridRecommender
from recommender import (
    CATALOGUE_PATH,
    TMDB_IMAGE_BASE_URL,
    all_genres,
    filter_and_sort,
    load_movies,
)

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎥", layout="wide")


@st.cache_data
def get_movies():
    return load_movies()


@st.cache_resource
def get_recommender(movies, cf_version):
    # cf_version (the file's mtime) is only a cache key: a fresh data/cf.npz rebuilds the model.
    return HybridRecommender.load(movies)


def cf_version():
    return CF_PATH.stat().st_mtime if CF_PATH.exists() else None


@st.cache_data
def get_labels(movies):
    # Most-voted first, so the well-known match shows at the top of the search.
    return movies.sort_values("Votes", ascending=False)["Label"].tolist()


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def fetch_tmdb_poster(title, year):
    """Look a poster up on TMDB by title and year. Returns None on any failure."""
    if not TMDB_API_KEY:
        return None
    params = {"api_key": TMDB_API_KEY, "query": title}
    if year is not None:
        params["primary_release_year"] = int(year)
    try:
        response = requests.get(TMDB_SEARCH_URL, params=params, timeout=5)
        response.raise_for_status()
        results = response.json().get("results") or []
    except (requests.RequestException, ValueError):
        return None
    for result in results:
        if result.get("poster_path"):
            return f"{TMDB_IMAGE_BASE_URL}{result['poster_path']}"
    return None


def poster_url(row):
    link = row.get("Poster_URL")
    if isinstance(link, str) and link.startswith(TMDB_IMAGE_BASE_URL):
        return link  # the TMDB catalogue already knows its posters: no API call needed
    year = None if pd.isna(row["Year"]) else int(row["Year"])
    url = fetch_tmdb_poster(row["Title"], year)
    if url:
        return url
    # The dataset's own (small) IMDb poster is the fallback.
    return link if isinstance(link, str) and link else None


def fmt(value, digits=1):
    return "–" if pd.isna(value) else f"{value:.{digits}f}"


def movie_card(row, reason=None):
    left, right = st.columns([1, 4])
    with left:
        url = poster_url(row)
        if url:
            st.image(url, width=150)
        else:
            st.markdown("🎞️ *No poster*")
    with right:
        st.markdown(f"### {row['Title']} ({row['Year'] if not pd.isna(row['Year']) else '?'})")
        votes = "" if pd.isna(row["Votes"]) else f" ({int(row['Votes']):,} votes)"
        meta = "" if pd.isna(row["Meta_score"]) else f" · **Metascore:** {fmt(row['Meta_score'], 0)}"
        st.write(
            f"**{RATING_NAME}:** {fmt(row['Rating'])}{votes}{meta} · "
            f"**Genre:** {row['Genre']} · **Director:** {row['Director'] or '–'}"
        )
        if reason:
            st.caption(f"💡 {reason}")
        st.write(row["Overview"])
    st.divider()


def reset_page():
    st.session_state.page = 1


movies = get_movies()
recommender = get_recommender(movies, cf_version())
USING_TMDB = CATALOGUE_PATH.exists()
RATING_NAME = "TMDB rating" if USING_TMDB else "IMDb"

if not USING_TMDB and not TMDB_API_KEY:
    st.info("No TMDB_API_KEY set, so small IMDb posters are shown instead. See .env.example.")

st.title("🎥 Movie Recommendation System")
tab_recommend, tab_top = st.tabs(["Recommendations", "Top Movies"])

with tab_recommend:
    st.caption(f"{len(movies):,} movies in the catalogue. Type to search.")
    liked = st.multiselect("Select movies you liked/watched:", options=get_labels(movies))
    diversity = st.slider("Variety", 0.0, 0.8, 0.3, 0.1,
                          help="Higher values mean fewer sequels and near-duplicates.")
    if st.button("Get Recommendations", key="recommend_button"):
        if not liked:
            st.error("Please select at least one movie.")
        else:
            results = recommender.recommend(liked, top_n=10, diversity=diversity)
            st.write("🎬 **Movies you might like:**")
            for _, row in results.iterrows():
                movie_card(row, row["Reason"])

with tab_top:
    if "page" not in st.session_state:
        st.session_state.page = 1

    genre = st.selectbox("Filter by genre:", ["All"] + all_genres(movies), on_change=reset_page)
    sort_options = {"Rating": "Weighted_Rating", "Most voted": "Votes", "Newest": "Year"}
    if movies["Meta_score"].notna().any():
        sort_options["Meta Score"] = "Meta_score"
    sort_label = st.radio("Sort by:", list(sort_options), horizontal=True, on_change=reset_page)
    sort_by = sort_options[sort_label]
    page_size = st.radio("Number of movies to display:", [10, 50, 100], horizontal=True, on_change=reset_page)

    page_movies, total_pages, page = filter_and_sort(movies, genre, sort_by, page_size, st.session_state.page)
    st.caption("Ratings are weighted by vote count, so films with few votes don't top the list.")
    st.session_state.page = page

    for _, row in page_movies.iterrows():
        movie_card(row)

    def change_page(delta):
        st.session_state.page = min(max(st.session_state.page + delta, 1), total_pages)

    col_prev, col_label, col_next = st.columns([1, 13, 1])
    with col_prev:
        st.button("←", on_click=change_page, args=(-1,), disabled=page <= 1)
    with col_label:
        st.markdown(
            f"<div style='text-align: center;'><strong>Page {page} of {total_pages}</strong></div>",
            unsafe_allow_html=True,
        )
    with col_next:
        st.button("→", on_click=change_page, args=(1,), disabled=page >= total_pages)

if USING_TMDB:
    st.divider()
    st.caption("Movie data and posters from [TMDB](https://www.themoviedb.org). "
               "This product uses the TMDB API but is not endorsed or certified by TMDB.")
