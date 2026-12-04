import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recommender import LEGACY_PATH, all_genres, build_model, filter_and_sort, load_movies, recommend  # noqa: E402


@pytest.fixture(scope="module")
def data():
    movies = load_movies(LEGACY_PATH)
    tfidf, quality = build_model(movies)
    return movies, tfidf, quality


def label(movies, title):
    return movies.loc[movies["Title"] == title, "Label"].iloc[0]


def test_keeps_movies_missing_display_only_fields(data):
    movies, _, _ = data
    assert len(movies) == 1000
    assert movies["Label"].is_unique


def test_sequels_rank_first(data):
    movies, tfidf, quality = data
    recs = recommend(movies, tfidf, quality, [label(movies, "Toy Story")], top_n=3)
    assert set(recs["Title"]) == {"Toy Story 2", "Toy Story 3", "Toy Story 4"}


def test_excludes_liked_and_returns_top_n(data):
    movies, tfidf, quality = data
    liked = [label(movies, "Alien"), label(movies, "The Dark Knight")]
    recs = recommend(movies, tfidf, quality, liked, top_n=10)
    assert len(recs) == 10
    assert not set(recs["Label"]) & set(liked)
    assert recs["Score"].is_monotonic_decreasing


def test_unknown_selection_returns_empty(data):
    movies, tfidf, quality = data
    assert recommend(movies, tfidf, quality, ["Not a movie (1900)"]).empty


def test_paging_clamps_and_filters(data):
    movies, _, _ = data
    page, total, current = filter_and_sort(movies, "Western", "Weighted_Rating", 10, 99)
    assert current == total
    assert all("Western" in g for g in page["Genre"])
    _, total, current = filter_and_sort(movies.iloc[0:0], "All", "Weighted_Rating", 10, 1)
    assert (total, current) == (1, 1)
    assert "Drama" in all_genres(movies)
