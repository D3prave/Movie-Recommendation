import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_catalogue as bc  # noqa: E402
import features  # noqa: E402
import nl_search  # noqa: E402
from features import Filters, Profile  # noqa: E402
from engine import HybridRecommender  # noqa: E402
from recommender import LEGACY_PATH, load_movies  # noqa: E402
from synthetic import fake_details  # noqa: E402


@pytest.fixture(scope="module")
def legacy(tmp_path_factory):
    movies = load_movies(LEGACY_PATH)
    return movies, HybridRecommender.load(movies, data_dir=tmp_path_factory.mktemp("none"))


@pytest.fixture(scope="module")
def tmdb(tmp_path_factory):
    details = fake_details(2000, seed=3)
    for i, d in enumerate(details[:200]):
        d["original_language"] = "ko" if i % 2 else "fr"
    path = tmp_path_factory.mktemp("cat") / "movies.parquet"
    bc.to_frame(details).to_parquet(path, index=False)
    movies = load_movies(path)
    return movies, HybridRecommender.load(movies, data_dir=path.parent)


def label(movies, title):
    return movies.loc[movies["Title"] == title, "Label"].iloc[0]


# ---- loaders ---------------------------------------------------------------- #
def test_new_columns(legacy, tmdb):
    movies, _ = legacy
    assert movies["Runtime"].notna().all() and movies["TMDB_ID"].isna().all()
    assert movies.loc[movies["Title"] == "The Godfather", "Runtime"].iloc[0] == 175
    movies, _ = tmdb
    assert movies["TMDB_ID"].notna().all()
    assert set(movies["Language"]) >= {"en", "ko", "fr"}


# ---- several movies, disliked, filters -------------------------------------- #
def test_several_liked_and_disliked(legacy):
    movies, rec = legacy
    liked = [label(movies, "Toy Story"), label(movies, "The Dark Knight")]
    base = features.recommend_for(rec, liked, top_n=20, diversity=0)
    steered = features.recommend_for(rec, liked, [label(movies, "Batman Begins")], top_n=20,
                                     diversity=0)
    assert not set(base["Label"]) & set(liked)
    assert {"Toy Story 2", "The Dark Knight Rises"} <= set(base["Title"])
    assert "Batman Begins" not in set(steered["Title"])
    rank = lambda df, t: list(df["Title"]).index(t) if t in set(df["Title"]) else 99  # noqa: E731
    assert rank(steered, "The Dark Knight Rises") > rank(base, "The Dark Knight Rises")
    assert "Reason" in steered


def test_filters(legacy, tmdb):
    movies, rec = legacy
    f = Filters(years=(1990, 2009), genres=["Drama"], runtime=(90, 130), min_votes=50000)
    recs = features.recommend_for(rec, [label(movies, "Alien")], filters=f, top_n=10)
    assert len(recs) == 10
    assert recs["Year"].between(1990, 2009).all()
    assert recs["Runtime"].between(90, 130).all()
    assert all("Drama" in g for g in recs["Genre"])
    assert "Alien" not in set(recs["Title"])

    movies, rec = tmdb
    recs = features.pick_top(movies, features.quality_scores(movies), Filters(languages=["ko"]), 20)
    assert len(recs) == 20 and set(recs["Language"]) == {"ko"}
    assert recs["Score"].is_monotonic_decreasing


def test_streaming_filter_checks_best_first_and_stops(tmdb):
    movies, _ = tmdb
    scores = features.quality_scores(movies)
    checked = []

    def check(row):
        checked.append(row["TMDB_ID"])
        return int(row["TMDB_ID"]) % 3 == 0

    recs = features.pick_top(movies, scores, Filters(providers=["Netflix"]), 5, streaming_check=check)
    assert len(recs) == 5 and all(int(i) % 3 == 0 for i in recs["TMDB_ID"])
    assert len(checked) <= 40  # stopped after the first chunk
    features.pick_top(movies, scores, Filters(), 5, streaming_check=check)
    assert len(checked) <= 40  # no services picked: no lookups


def test_streaming_filter_asks_for_more_when_few_stream(legacy):
    movies, rec = legacy
    seen = []

    def check(row):
        seen.append(row.name)
        return not pd.isna(row["Year"]) and row["Year"] < 1960

    recs = features.recommend_for(rec, [label(movies, "Toy Story")], top_n=5,
                                  filters=Filters(providers=["X"]), streaming_check=check)
    assert len(recs) == 5 and (recs["Year"] < 1960).all()
    assert len(seen) == len(set(seen)) <= features.MAX_STREAMING_CHECKS


# ---- profile ------------------------------------------------------------------ #
def test_profile_round_trip_and_personal_picks(legacy, tmp_path):
    movies, rec = legacy
    path = tmp_path / "profile.json"
    p = Profile(path)
    row = lambda t: movies[movies["Title"] == t].iloc[0]  # noqa: E731
    p.rate(row("Toy Story"), 5)
    p.rate(row("Finding Nemo"), 4)
    p.rate(row("The Exorcist"), 1)
    p.rate(row("Heat"), 3)
    p.toggle_watchlist(row("Up"))

    p2 = Profile(path)
    assert p2.rating(row("Toy Story")) == 5 and p2.in_watchlist(row("Up"))
    loved, liked, disliked = p2.rated_labels(movies)
    assert (len(loved), len(liked), len(disliked)) == (1, 1, 1)
    recs = features.personal_recommendations(rec, p2, top_n=10, diversity=0)
    assert len(recs) == 10
    assert not set(recs["Title"]) & {"Toy Story", "Finding Nemo", "The Exorcist", "Heat"}
    assert "Toy Story 2" in set(recs["Title"])
    assert list(p2.watchlist_movies(movies)["Title"]) == ["Up"]

    p2.toggle_watchlist(row("Up"))
    p2.rate(row("Heat"), None)
    p3 = Profile(path)
    assert not p3.watchlist and p3.rating(row("Heat")) is None
    p3.import_json(p.to_json())
    assert p3.in_watchlist(row("Up"))


def test_profile_ignores_corrupt_file(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text("{not json")
    assert Profile(path).ratings == {}


def test_nothing_rated_gives_empty_personal_picks(legacy, tmp_path):
    _, rec = legacy
    assert features.personal_recommendations(rec, Profile(tmp_path / "p.json")).empty


# ---- natural-language search -------------------------------------------------- #
@pytest.fixture(scope="module")
def search_env(legacy):
    movies, rec = legacy
    return movies, rec, nl_search.build_title_index(movies)


@pytest.mark.parametrize("query, seeds, years, genres, runtime, moods", [
    ("slow-burn sci-fi like Arrival", ["Arrival"], None, ["Sci-Fi"], None, ["slow-burn"]),
    ("feel-good 90s comedy", [], (1990, 1999), ["Comedy"], None, ["feel-good"]),
    ("westerns from the 1960s", [], (1960, 1969), ["Western"], None, []),
    ("horror from the 2010s under 100 minutes", [], (2010, 2019), ["Horror"], (0, 100), []),
    ("something like Heat and Ronin but short", ["Heat"], None, [], (0, 100), []),
    ("crime after 2005", [], (2005, nl_search.THIS_YEAR), ["Crime"], None, []),
    ("like The French Connection", ["The French Connection"], None, [], None, []),
])
def test_parse(search_env, query, seeds, years, genres, runtime, moods):
    movies, _, titles = search_env
    q = nl_search.parse_query(query, movies, titles)
    assert [movies.loc[movies["Label"] == s, "Title"].iloc[0] for s in q.seeds][:len(seeds)] == seeds
    assert q.filters.years == years
    assert q.filters.genres == genres
    assert q.filters.runtime == runtime
    assert q.moods == moods
    assert q.filters.languages == []  # "French" inside a title is not a language


def test_search_results_respect_parsed_filters(search_env):
    movies, rec, titles = search_env
    results, q = nl_search.search(rec, "sci-fi like Alien from the 80s", 5,
                                  title_index=titles)
    assert len(results) == 5
    assert "Alien" not in set(results["Title"])
    assert results["Year"].between(1980, 1989).all()
    assert all("Sci-Fi" in g for g in results["Genre"])


def test_search_free_text_and_notes(search_env):
    movies, rec, titles = search_env
    results, q = nl_search.search(rec, "toy collector rescue mission", 3, title_index=titles)
    assert "Toy Story 2" in set(results["Title"])
    _, q = nl_search.search(rec, "korean thriller like Zzzqqq Film", 3,
                            title_index=titles)
    assert any("language" in n for n in q.notes)
    assert any("Zzzqqq" in n for n in q.notes)


def test_search_language_on_tmdb_catalogue(tmdb):
    movies, rec = tmdb
    results, q = nl_search.search(rec, "korean drama", 5)
    assert q.filters.languages == ["ko"]
    assert set(results["Language"]) <= {"ko"}


def test_in_memory_profile_reports_every_change(legacy):
    movies, _ = legacy
    saved = []
    p = Profile(path=None, on_save=saved.append)
    row = movies[movies["Title"] == "Up"].iloc[0]
    p.rate(row, 4)
    p.toggle_watchlist(row)
    p.set_setting("region", "PL")
    assert len(saved) == 3
    q = Profile(path=None, text=saved[-1], on_save=lambda _: None)
    assert q.rating(row) == 4 and q.in_watchlist(row) and q.settings["region"] == "PL"
    for bad in ("", "not json", "[1, 2]", None):
        assert Profile(path=None, text=bad, on_save=lambda _: None).ratings == {}
