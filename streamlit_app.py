import os

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

from recommender import all_genres, build_model, filter_and_sort, load_movies, recommend

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w342"

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎥", layout="wide")


@st.cache_data
def get_movies():
    return load_movies()


@st.cache_resource
def get_model(movies):
    return build_model(movies)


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
    year = None if pd.isna(row["Year"]) else int(row["Year"])
    url = fetch_tmdb_poster(row["Title"], year)
    if url:
        return url
    # The dataset's own (small) IMDb poster is the fallback.
    link = row.get("Poster_Link")
    return link if isinstance(link, str) and link else None


def fmt(value, digits=1):
    return "–" if pd.isna(value) else f"{value:.{digits}f}"


def movie_card(row):
    left, right = st.columns([1, 4])
    with left:
        url = poster_url(row)
        if url:
            st.image(url, width=150)
        else:
            st.markdown("🎞️ *No poster*")
    with right:
        st.markdown(f"### {row['Title']} ({row['Year'] if not pd.isna(row['Year']) else '?'})")
        st.write(
            f"**IMDb:** {fmt(row['IMDB_Rating'])} · **Metascore:** {fmt(row['Meta_score'], 0)} · "
            f"**Genre:** {row['Genre']} · **Director:** {row['Director']}"
        )
        st.write(row["Overview"])
    st.divider()


def reset_page():
    st.session_state.page = 1


movies = get_movies()
tfidf, quality = get_model(movies)

if not TMDB_API_KEY:
    st.info("No TMDB_API_KEY set, so small IMDb posters are shown instead. See .env.example.")

st.title("🎥 Movie Recommendation System")
tab_recommend, tab_top = st.tabs(["Recommendations", "Top Movies"])

with tab_recommend:
    liked = st.multiselect("Select movies you liked/watched:", options=movies["Label"].tolist())
    if st.button("Get Recommendations", key="recommend_button"):
        if not liked:
            st.error("Please select at least one movie.")
        else:
            results = recommend(movies, tfidf, quality, liked)
            st.write("🎬 **Movies you might like:**")
            for _, row in results.iterrows():
                movie_card(row)

with tab_top:
    if "page" not in st.session_state:
        st.session_state.page = 1

    genre = st.selectbox("Filter by genre:", ["All"] + all_genres(movies), on_change=reset_page)
    sort_label = st.radio("Sort by:", ["IMDb Rating", "Meta Score"], horizontal=True, on_change=reset_page)
    sort_by = "IMDB_Rating" if sort_label == "IMDb Rating" else "Meta_score"
    page_size = st.radio("Number of movies to display:", [10, 50, 100], horizontal=True, on_change=reset_page)

    page_movies, total_pages, page = filter_and_sort(movies, genre, sort_by, page_size, st.session_state.page)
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
