import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_catalogue as bc  # noqa: E402
import features  # noqa: E402
import nl_search  # noqa: E402
from features import Filters, Profile  # noqa: E402
from recommender import LEGACY_PATH, build_model, load_movies  # noqa: E402
from synthetic import fake_details  # noqa: E402


@pytest.fixture(scope="module")
def legacy():
    movies = load_movies(LEGACY_PATH)
    return movies, build_model(movies)


@pytest.fixture(scope="module")
def tmdb(tmp_path_factory):
    details = fake_details(2000, seed=3)
    for i, d in enumerate(details[:200]):
        d["original_language"] = "ko" if i % 2 else "fr"
    path = tmp_path_factory.mktemp("cat") / "movies.parquet"
    bc.to_frame(details).to_parquet(path, index=False)
    movies = load_movies(path)
    return movies, build_model(movies)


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
def test_score_all_matches_recommend(legacy):
    movies, model = legacy
    liked = [label(movies, "Toy Story")]
    scores = features.score_all(movies, model, liked)
    assert np.isnan(scores[movies["Label"] == liked[0]]).all()
    top = movies.iloc[np.argsort(-np.nan_to_num(scores, nan=-1))[:3]]
    assert set(top["Title"]) == {"Toy Story 2", "Toy Story 3", "Toy Story 4"}
    assert features.score_all(movies, model, ["Not a movie (1900)"]) is None


def test_disliked_pushes_similar_films_down(legacy):
    movies, model = legacy
    liked = [label(movies, "Toy Story"), label(movies, "The Dark Knight")]
    base, _ = features.combined_scores(movies, model, loved=liked)
    steered, seen = features.combined_scores(movies, model, loved=liked,
                                             disliked=[label(movies, "Batman Begins")])
    assert seen.sum() == 3
    i = movies.index[movies["Title"] == "The Dark Knight Rises"][0]
    j = movies.index[movies["Title"] == "Toy Story 2"][0]
    assert steered[i] < base[i]
    assert base[i] - steered[i] > 2 * (base[j] - steered[j])  # Toy Story 2 barely moves
    assert features.combined_scores(movies, model, disliked=liked)[0] is None


def test_filters(legacy, tmdb):
    movies, model = legacy
    scores, seen = features.combined_scores(movies, model, loved=[label(movies, "Alien")])
    f = Filters(years=(1990, 2009), genres=["Drama"], runtime=(90, 130), min_votes=50000)
    recs = features.pick_top(movies, scores, f, 10, exclude=seen)
    assert len(recs) == 10 and recs["Score"].is_monotonic_decreasing
    assert recs["Year"].between(1990, 2009).all()
    assert recs["Runtime"].between(90, 130).all()
    assert all("Drama" in g for g in recs["Genre"])
    assert "Alien" not in set(recs["Title"])

    movies, model = tmdb
    scores = features.quality_scores(movies)
    recs = features.pick_top(movies, scores, Filters(languages=["ko"]), 20)
    assert len(recs) == 20 and set(recs["Language"]) == {"ko"}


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
    recs = features.pick_top(movies, scores, Filters(), 5, streaming_check=check)
    assert len(checked) <= 40  # no services picked: no lookups


# ---- profile ------------------------------------------------------------------ #
def test_profile_round_trip_and_personal_picks(legacy, tmp_path):
    movies, model = legacy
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
    recs = features.personal_recommendations(movies, model, p2, top_n=10)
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
    movies, model = legacy
    assert features.personal_recommendations(movies, model, Profile(tmp_path / "p.json")).empty


# ---- natural-language search -------------------------------------------------- #
@pytest.fixture(scope="module")
def search_env(legacy):
    movies, model = legacy
    return movies, model, nl_search.TextIndex(movies), nl_search.build_title_index(movies)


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
    movies, _, _, titles = search_env
    q = nl_search.parse_query(query, movies, titles)
    assert [movies.loc[movies["Label"] == s, "Title"].iloc[0] for s in q.seeds][:len(seeds)] == seeds
    assert q.filters.years == years
    assert q.filters.genres == genres
    assert q.filters.runtime == runtime
    assert q.moods == moods
    assert q.filters.languages == []  # "French" inside a title is not a language


def test_search_results_respect_parsed_filters(search_env):
    movies, model, text, titles = search_env
    results, q = nl_search.search(movies, model, text, "sci-fi like Alien from the 80s", 5,
                                  title_index=titles)
    assert len(results) == 5
    assert "Alien" not in set(results["Title"])
    assert results["Year"].between(1980, 1989).all()
    assert all("Sci-Fi" in g for g in results["Genre"])


def test_search_free_text_and_notes(search_env):
    movies, model, text, titles = search_env
    results, q = nl_search.search(movies, model, text, "toy collector rescue mission", 3, title_index=titles)
    assert "Toy Story 2" in set(results["Title"])
    _, q = nl_search.search(movies, model, text, "korean thriller like Zzzqqq Film", 3,
                            title_index=titles)
    assert any("language" in n for n in q.notes)
    assert any("Zzzqqq" in n for n in q.notes)


def test_search_language_on_tmdb_catalogue(tmdb):
    movies, model = tmdb
    text = nl_search.TextIndex(movies)
    results, q = nl_search.search(movies, model, text, "korean drama", 5)
    assert q.filters.languages == ["ko"]
    assert set(results["Language"]) <= {"ko"}
