import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_catalogue as bc  # noqa: E402
from recommender import TMDB_IMAGE_BASE_URL, build_model, filter_and_sort, load_movies, recommend  # noqa: E402
from synthetic import fake_details  # noqa: E402


@pytest.fixture(scope="module")
def catalogue(tmp_path_factory):
    details = fake_details(3000)
    # Hand-made films that should find each other.
    base = dict(tagline="", runtime=100, original_language="en", popularity=50.0,
                poster_path="/x.jpg", adult=False, imdb_id="")
    details += [
        dict(base, id=900001, title="Starfall", release_date="2001-05-01",
             genres=["Science Fiction", "Adventure"], directors=["Ada Quill"],
             cast=["Rex Vane", "Mo Lark"], keywords=["spaceship", "first contact"],
             overview="A crew aboard a failing spaceship makes first contact with a silent alien fleet.",
             vote_average=8.0, vote_count=50000),
        dict(base, id=900002, title="Starfall II", release_date="2004-05-01",
             genres=["Science Fiction", "Adventure"], directors=["Ada Quill"],
             cast=["Rex Vane", "Mo Lark"], keywords=["spaceship", "first contact", "sequel"],
             overview="The spaceship crew returns as the alien fleet breaks its silence.",
             vote_average=7.4, vote_count=30000),
        dict(base, id=900003, title="Starfall", release_date="1960-01-01",
             genres=["Drama"], directors=["Old Timer"], cast=["Someone Else"], keywords=[],
             overview="A farmer's daughter falls for a travelling preacher.",
             vote_average=6.0, vote_count=300),
        dict(base, id=900004, title="Obscure Gem", release_date="2010-01-01",
             genres=["Drama"], directors=["Nobody"], cast=["No One"], keywords=[],
             overview="A quiet film.", vote_average=10.0, vote_count=101),
        dict(base, id=900005, title="No Overview", release_date="2011-01-01",
             genres=["Drama"], directors=[], cast=[], keywords=[], overview="",
             vote_average=7.0, vote_count=500),
        dict(base, id=900006, title="Adult", release_date="2011-01-01", adult=True,
             genres=["Drama"], directors=[], cast=[], keywords=[], overview="x",
             vote_average=7.0, vote_count=500),
    ]
    path = tmp_path_factory.mktemp("data") / "movies.parquet"
    bc.to_frame(details).to_parquet(path, index=False)
    movies = load_movies(path)
    tfidf, quality = build_model(movies)
    return movies, tfidf, quality


def test_loads_tmdb_catalogue(catalogue):
    movies, _, _ = catalogue
    assert movies["Label"].is_unique
    assert "No Overview" not in set(movies["Title"])  # nothing to recommend from
    assert "Adult" not in set(movies["Title"])
    assert {"Starfall (2001)", "Starfall (1960)"} <= set(movies["Label"])
    assert movies["Poster_URL"].str.startswith(TMDB_IMAGE_BASE_URL).all()
    assert movies["Meta_score"].isna().all()


def test_sequel_found_among_thousands(catalogue):
    movies, tfidf, quality = catalogue
    recs = recommend(movies, tfidf, quality, ["Starfall (2001)"], top_n=3)
    assert recs.iloc[0]["Label"] == "Starfall II (2004)"
    assert "Starfall (1960)" not in set(recs["Label"])


def test_top_n_and_order(catalogue):
    movies, tfidf, quality = catalogue
    liked = ["Starfall (2001)", "Starfall (1960)"]
    recs = recommend(movies, tfidf, quality, liked, top_n=25)
    assert len(recs) == 25
    assert not set(recs["Label"]) & set(liked)
    assert recs["Score"].is_monotonic_decreasing


def test_weighted_rating_demotes_few_votes(catalogue):
    movies, _, _ = catalogue
    page, _, _ = filter_and_sort(movies, "Drama", "Weighted_Rating", 10, 1)
    assert "Obscure Gem" not in set(page["Title"])  # a 10.0 from 101 votes
    gem = movies.loc[movies["Title"] == "Obscure Gem", "Weighted_Rating"].iloc[0]
    assert gem < 10.0


def test_genre_filter_is_exact(catalogue):
    movies, _, _ = catalogue
    page, _, _ = filter_and_sort(movies, "Fiction", "Votes", 100, 1)
    assert page.empty  # "Fiction" alone must not match "Science Fiction"
    page, _, _ = filter_and_sort(movies, "Science Fiction", "Votes", 100, 1)
    assert all("Science Fiction" in g.split(", ") for g in page["Genre"])


class FakeClient:
    """Answers /discover/movie with `per_year` results for every year window."""

    def __init__(self, per_window):
        self.per_window = per_window
        self.calls = []

    def get(self, path, **params):
        self.calls.append(params)
        n = self.per_window(params["primary_release_date.gte"], params["primary_release_date.lte"])
        pages = -(-n // 20)
        start = (params["page"] - 1) * 20
        key = hash((params["primary_release_date.gte"], params["primary_release_date.lte"]))
        ids = [abs(key) % 10**9 + i for i in range(start, min(start + 20, n))]
        return {"total_pages": pages, "results": [{"id": i} for i in ids]}


def test_discover_splits_windows_over_page_cap():
    # A window with more than 500 pages of results must be split in half.
    def per_window(gte, lte):
        return 12000 if (gte, lte) == ("2020-01-01", "2020-12-31") else 30
    client = FakeClient(per_window)
    ids = bc._discover_window(client, 100, "2020-01-01", "2020-12-31")
    assert len(ids) == 60  # two halves of 30
    assert all(p["page"] <= bc.DISCOVER_PAGE_CAP for p in client.calls)


def test_slim_details_and_cache_roundtrip(tmp_path):
    raw = {
        "id": 7, "title": "T", "release_date": "1999-01-01", "genres": [{"name": "Drama"}],
        "overview": "o", "credits": {
            "cast": [{"name": "B", "order": 1}, {"name": "A", "order": 0}],
            "crew": [{"name": "D", "job": "Director"}, {"name": "W", "job": "Writer"}]},
        "keywords": {"keywords": [{"name": "k"}]}, "vote_average": 7.0, "vote_count": 10,
    }
    slim = bc.slim_details(raw)
    assert slim["cast"] == ["A", "B"] and slim["directors"] == ["D"] and slim["keywords"] == ["k"]
    path = tmp_path / "details.jsonl"
    path.write_text('{"id": 7, "title": "T"}\n{"id": 8, "tit')  # last line cut off
    assert list(bc.load_cache(path)) == [7]
