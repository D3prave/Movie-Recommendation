import os
import time

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

import features
import nl_search
from data_sync import sync_all
from engine import CF_PATH, HybridRecommender
from features import Filters, movie_key
from profile_store import get_profile, where_saved
from recommender import (
    CATALOGUE_PATH,
    TMDB_IMAGE_BASE_URL,
    all_genres,
    filter_and_sort,
    load_movies,
)
from watch_providers import DEFAULT_REGION, WatchProviders, streaming_check

load_dotenv()


def _copy_secrets_to_env(*names):
    """Streamlit Cloud keeps keys in st.secrets. Copy them into the environment,
    where data_sync and the rest of the app look for them."""
    for name in names:
        if os.getenv(name):
            continue
        try:
            value = st.secrets.get(name)
        except Exception:  # no secrets file (a local run): nothing to copy
            return
        if value:
            os.environ[name] = str(value)


_copy_secrets_to_env("TMDB_API_KEY", "DATA_KEY", "TMDB_REGION")

TMDB_API_KEY = (os.getenv("TMDB_API_KEY") or "").strip().strip("'\"") or None
if TMDB_API_KEY == "Your_API_Key":
    TMDB_API_KEY = None
TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
SEARCH_EXAMPLES = [
    "slow-burn sci-fi like Arrival",
    "feel-good 90s comedy",
    "korean thriller after 2010",
    "mind-bending movies like Inception and Memento",
    "short horror from the 80s",
]

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎥", layout="wide")


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource
def _sync_state():
    return {"last_try": 0.0}


def sync_data():
    """Pull the latest published data (only when DATA_KEY is set, e.g. on Streamlit
    Cloud). Cheap when the local copy is recent; otherwise tried at most every 5
    minutes, so a missing or failed download is retried soon but not on every click."""
    state = _sync_state()
    if time.time() - state["last_try"] < 300:
        return
    state["last_try"] = time.time()
    for name, status in sync_all().items():
        print(f"data sync: {name}: {status}")  # shows in the Streamlit Cloud logs


def catalogue_mtime():
    return CATALOGUE_PATH.stat().st_mtime if CATALOGUE_PATH.exists() else None


@st.cache_data(max_entries=1, show_spinner="Loading the movie catalogue…")
def get_movies(version):
    # version (the catalogue file's time) is only a cache key: when sync_data
    # downloads a newer catalogue, the next run loads it without a restart.
    return load_movies()


@st.cache_resource(max_entries=1)
def get_recommender(movies, cf_version):
    # cf_version (the file's mtime) is only a cache key: a fresh data/cf.npz rebuilds the model.
    return HybridRecommender.load(movies)


def catalogue_version(movies):
    mtime = CATALOGUE_PATH.stat().st_mtime if CATALOGUE_PATH.exists() else None
    return len(movies), mtime


def cf_version():
    return CF_PATH.stat().st_mtime if CF_PATH.exists() else None


@st.cache_resource(max_entries=1)
def get_title_index(_movies, version):
    # version changes whenever the catalogue does (count + file time), so a
    # downloaded refresh rebuilds the index instead of reusing stale row numbers.
    return nl_search.build_title_index(_movies)


@st.cache_data(max_entries=1)
def get_labels(movies):
    # Most-voted first, so the well-known match shows at the top of the search.
    return movies.sort_values("Votes", ascending=False)["Label"].tolist()


@st.cache_resource
def get_watch_client():
    return WatchProviders(TMDB_API_KEY) if TMDB_API_KEY else None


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


sync_data()
movies = get_movies(catalogue_mtime())
recommender = get_recommender(movies, cf_version())
profile = get_profile()
watch = get_watch_client()
USING_TMDB = CATALOGUE_PATH.exists()
RATING_NAME = "TMDB rating" if USING_TMDB else "IMDb"
HAS_LANGUAGE = movies["Language"].astype(bool).any()
HAS_RUNTIME = movies["Runtime"].notna().any()
CAN_STREAM = watch is not None and movies["TMDB_ID"].notna().any()


# --------------------------------------------------------------------------- #
# Movie cards
# --------------------------------------------------------------------------- #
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


def where_to_watch(row):
    if not CAN_STREAM or pd.isna(row.get("TMDB_ID")):
        return
    region = profile.settings.get("region", DEFAULT_REGION)
    offers = watch.for_movie(int(row["TMDB_ID"]), region)
    if offers is None:
        return
    if not offers:
        st.caption(f"📺 Not streaming in {region} right now.")
        return
    mine = set(profile.settings.get("services") or [])
    parts = []
    for kind, word in (("flatrate", "Stream"), ("free", "Free"), ("ads", "Free with ads"),
                       ("rent", "Rent"), ("buy", "Buy")):
        names = offers.get(kind) or []
        if names:
            shown = [f"**{n}**" if n in mine else n for n in names[:6]]
            parts.append(f"{word}: {', '.join(shown)}")
    link = f" · [details]({offers['link']})" if offers.get("link") else ""
    st.caption("📺 " + " · ".join(parts) + link + " · *via JustWatch*")


def rate_movie(row, widget_key):
    index = st.session_state.get(widget_key)
    profile.rate(row, None if index is None else index + 1)


def movie_card(row, context):
    key = movie_key(row)
    left, right = st.columns([1, 4])
    with left:
        url = poster_url(row)
        if url:
            st.image(url, width=150)
        else:
            st.markdown("🎞️ *No poster*")
    with right:
        year = row["Year"] if not pd.isna(row["Year"]) else "?"
        st.markdown(f"### {row['Title']} ({year})")
        votes = "" if pd.isna(row["Votes"]) else f" ({int(row['Votes']):,} votes)"
        meta = "" if pd.isna(row["Meta_score"]) else f" · **Metascore:** {fmt(row['Meta_score'], 0)}"
        runtime = "" if pd.isna(row.get("Runtime")) else f" · {int(row['Runtime'])} min"
        lang = f" · {features.language_name(row['Language'])}" if row.get("Language") else ""
        st.write(
            f"**{RATING_NAME}:** {fmt(row['Rating'])}{votes}{meta} · "
            f"**Genre:** {row['Genre']} · **Director:** {row['Director'] or '–'}{runtime}{lang}"
        )
        if isinstance(row.get("Reason"), str) and row["Reason"]:
            st.caption(f"💡 {row['Reason']}")
        st.write(row["Overview"])
        where_to_watch(row)

        current = profile.rating(row)
        rate_col, list_col = st.columns([2, 3])
        with rate_col:
            # The key carries the saved rating, so the stars refresh when it changes elsewhere.
            widget_key = f"{context}_rate_{key}_{current}"
            st.feedback("stars", key=widget_key, default=None if current is None else current - 1,
                        on_change=rate_movie, args=(row, widget_key))
        with list_col:
            on_list = profile.in_watchlist(row)
            st.button("✓ On watchlist" if on_list else "＋ Watchlist", key=f"{context}_wl_{key}",
                      on_click=profile.toggle_watchlist, args=(row,),
                      help="Remove from watchlist" if on_list else "Save to watch later")
    st.divider()


def prefetch_offers(rows):
    """Look up where-to-watch for a whole list in parallel, before drawing the cards."""
    if CAN_STREAM and not rows.empty:
        watch.prefetch(rows["TMDB_ID"].dropna())


def show_results(results, context, empty_message):
    if results.empty:
        st.info(empty_message)
        return
    prefetch_offers(results)
    for _, row in results.iterrows():
        movie_card(row, context)


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
YEAR_MIN = int(movies["Year"].min()) if movies["Year"].notna().any() else 1900
YEAR_MAX = int(movies["Year"].max()) if movies["Year"].notna().any() else 2030
RUNTIME_MAX = 240


def filter_panel(prefix):
    """Filter controls in an expander. Returns a Filters object."""
    f = Filters()
    with st.expander("Filters"):
        c1, c2 = st.columns(2)
        with c1:
            years = st.slider("Release year", YEAR_MIN, YEAR_MAX, (YEAR_MIN, YEAR_MAX),
                              key=f"{prefix}_years")
            if years != (YEAR_MIN, YEAR_MAX):
                f.years = years
            f.genres = st.multiselect("Genres (all of them)", all_genres(movies), key=f"{prefix}_genres")
            f.min_votes = st.select_slider("Minimum votes", [0, 100, 500, 1000, 5000, 20000, 100000],
                                           key=f"{prefix}_votes",
                                           help="Hide films few people have rated.")
        with c2:
            if HAS_RUNTIME:
                runtime = st.slider("Runtime (minutes)", 0, RUNTIME_MAX, (0, RUNTIME_MAX), step=10,
                                    key=f"{prefix}_runtime")
                if runtime != (0, RUNTIME_MAX):
                    f.runtime = (runtime[0], 10_000 if runtime[1] == RUNTIME_MAX else runtime[1])
            if HAS_LANGUAGE:
                codes = movies["Language"].value_counts().index.tolist()
                f.languages = st.multiselect("Original language", codes, key=f"{prefix}_lang",
                                             format_func=features.language_name)
            if CAN_STREAM:
                services = profile.settings.get("services") or []
                only_mine = st.toggle("Only what I can stream", key=f"{prefix}_stream",
                                      disabled=not services,
                                      help="Pick your services in the sidebar first."
                                      if not services else ", ".join(services))
                if only_mine and services:
                    f.providers = services
    return f


def stream_check(filters):
    if not (CAN_STREAM and filters.providers):
        return None
    return streaming_check(watch, filters.providers, profile.settings.get("region", DEFAULT_REGION))


# --------------------------------------------------------------------------- #
# Sidebar: streaming services
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("📺 Where you watch")
    if CAN_STREAM:
        regions = watch.regions() or [(DEFAULT_REGION, DEFAULT_REGION)]
        codes = [c for c, _ in regions]
        names = dict(regions)
        # Changes are saved from callbacks, before the next run hands the profile to storage.
        # The keys change once a browser profile has loaded, so the widgets pick up its values.
        gen = int(bool(st.session_state.get("browser_profile_loaded")))
        region = profile.settings.get("region", DEFAULT_REGION)
        st.selectbox("Country", codes, index=codes.index(region) if region in codes else 0,
                     format_func=lambda c: names.get(c, c), key=f"sb_region_{gen}",
                     on_change=lambda: profile.set_setting("region", st.session_state[f"sb_region_{gen}"]))
        region = st.session_state[f"sb_region_{gen}"]
        options = watch.services(region)
        saved = [s for s in profile.settings.get("services") or [] if s in options]
        st.multiselect("Your streaming services", options, default=saved, key=f"sb_services_{gen}",
                       on_change=lambda: profile.set_setting("services",
                                                             st.session_state[f"sb_services_{gen}"]))
        st.caption("Streaming data from JustWatch via TMDB. Used by the "
                   "\"Only what I can stream\" filter.")
    elif not TMDB_API_KEY:
        st.caption("Set TMDB_API_KEY in .env to see where each movie streams.")
    else:
        st.caption("Build the TMDB catalogue (scripts/build_catalogue.py) to see where movies stream.")
    st.divider()
    n_rated, n_list = len(profile.ratings), len(profile.watchlist)
    st.caption(f"⭐ {n_rated} rated · 📌 {n_list} on your watchlist")

if not USING_TMDB and not TMDB_API_KEY:
    st.info("No TMDB_API_KEY set, so small IMDb posters are shown instead. See .env.example.")

st.title("🎥 Movie Recommendation System")
tab_recommend, tab_search, tab_for_you, tab_mine, tab_top = st.tabs(
    ["Recommendations", "Search", "For you", "My movies", "Top Movies"])

# --------------------------------------------------------------------------- #
# Recommendations from several movies
# --------------------------------------------------------------------------- #
with tab_recommend:
    st.caption(f"{len(movies):,} movies in the catalogue. Pick as many as you like; type to search.")
    labels = get_labels(movies)
    liked = st.multiselect("Movies you liked:", options=labels, key="rec_liked")
    with st.expander("Steer away from (optional)"):
        disliked = st.multiselect("Movies you didn't enjoy:", options=labels, key="rec_disliked",
                                  help="Recommendations that resemble these are pushed down.")
    rec_filters = filter_panel("rec")
    c_n, c_var = st.columns(2)
    with c_n:
        top_n = st.radio("How many:", [10, 20, 50], horizontal=True, key="rec_n")
    with c_var:
        diversity = st.slider("Variety", 0.0, 0.8, 0.3, 0.1, key="rec_variety",
                              help="Higher values mean fewer sequels and near-duplicates.")
    if st.button("Get Recommendations", key="recommend_button", type="primary"):
        st.session_state.rec_go = True
    if st.session_state.get("rec_go"):
        if not liked:
            st.error("Please select at least one movie.")
        else:
            with st.spinner("Finding movies..."):
                results = features.recommend_for(recommender, liked, disliked, rec_filters, top_n,
                                                 streaming_check=stream_check(rec_filters),
                                                 diversity=diversity)
            st.write("🎬 **Movies you might like:**")
            show_results(results, "rec", "Nothing matches those filters. Try loosening them.")

# --------------------------------------------------------------------------- #
# Natural-language search
# --------------------------------------------------------------------------- #
with tab_search:
    st.caption("Describe what you're in the mood for. Mention movies (\"like Heat\"), genres, "
               "decades, length, language or a vibe.")
    query = st.text_input("What do you want to watch?", key="nl_query",
                          placeholder=SEARCH_EXAMPLES[0])
    st.caption("Try: " + " · ".join(f"*{e}*" for e in SEARCH_EXAMPLES[1:]))
    search_filters = Filters()
    if CAN_STREAM and profile.settings.get("services"):
        if st.toggle("Only what I can stream", key="nl_stream"):
            search_filters.providers = profile.settings["services"]
    if query.strip():
        with st.spinner("Searching..."):
            results, parsed = nl_search.search(
                recommender, query, top_n=15,
                streaming_check=stream_check(search_filters), extra_filters=search_filters,
                title_index=get_title_index(movies, catalogue_version(movies)))
        understood = parsed.describe()
        if understood:
            st.markdown("**Understood:** " + " · ".join(f"`{p}`" for p in understood))
        for note in parsed.notes:
            st.caption("ℹ️ " + note)
        show_results(results, "nl", "Nothing matched. Try fewer conditions.")

# --------------------------------------------------------------------------- #
# Personal recommendations from ratings
# --------------------------------------------------------------------------- #
with tab_for_you:
    loved, liked_4, disliked_rated = profile.rated_labels(movies)
    if not (loved or liked_4):
        st.info("Rate a few movies 4 or 5 stars (on any card) and personal picks will show up here. "
                "Low ratings steer recommendations away from similar films.")
    else:
        st.caption(f"Based on {len(loved)} five-star, {len(liked_4)} four-star and "
                   f"{len(disliked_rated)} low-rated movies. Movies you've rated are left out.")
        you_filters = filter_panel("you")
        with st.spinner("Personalising..."):
            results = features.personal_recommendations(recommender, profile, you_filters, 15,
                                                        streaming_check=stream_check(you_filters))
        show_results(results, "you", "Nothing matches those filters. Try loosening them.")

# --------------------------------------------------------------------------- #
# Ratings and watchlist
# --------------------------------------------------------------------------- #
with tab_mine:
    st.subheader("📌 Watchlist")
    show_results(profile.watchlist_movies(movies), "wl",
                 "Your watchlist is empty. Use ＋ Watchlist on any movie.")

    st.subheader("⭐ Your ratings")
    rated = profile.rated_movies(movies)
    if rated.empty:
        st.info("You haven't rated anything yet.")
    else:
        for _, row in rated.iterrows():
            c1, c2, c3 = st.columns([6, 2, 1])
            c1.write(f"{row['Title']} ({row['Year'] if not pd.isna(row['Year']) else '?'})")
            c2.write("⭐" * int(row["My_rating"]))
            c3.button("✕", key=f"unrate_{movie_key(row)}", help="Remove rating",
                      on_click=profile.remove_rating, args=(movie_key(row),))

    with st.expander("Back up or move your profile"):
        st.caption(where_saved(profile))
        st.download_button("Download profile (JSON)", profile.to_json(), "movie_profile.json",
                           mime="application/json")
        upload = st.file_uploader("Import a profile", type="json")
        if upload is not None and st.button("Merge into my profile"):
            try:
                profile.import_json(upload.getvalue().decode("utf-8"))
                st.success("Imported.")
            except (ValueError, UnicodeDecodeError):
                st.error("That file isn't a profile exported from this app.")

# --------------------------------------------------------------------------- #
# Top movies
# --------------------------------------------------------------------------- #
with tab_top:
    if "page" not in st.session_state:
        st.session_state.page = 1

    def reset_page():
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

    prefetch_offers(page_movies)
    for _, row in page_movies.iterrows():
        movie_card(row, "top")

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
               "This product uses the TMDB API but is not endorsed or certified by TMDB. "
               "Streaming availability from JustWatch.")
