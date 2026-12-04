import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_catalogue as bc  # noqa: E402
import build_cf  # noqa: E402
import build_embeddings  # noqa: E402
import engine  # noqa: E402
from engine import HybridRecommender, VectorIndex, franchise_groups, franchise_key, mmr  # noqa: E402
from recommender import LEGACY_PATH, load_movies  # noqa: E402
from synthetic import fake_details  # noqa: E402


class FakeEncoder:
    """Stands in for a sentence model: hashed bag of words, randomly projected."""

    def __init__(self, dim=48):
        self.hasher = HashingVectorizer(n_features=2 ** 12, alternate_sign=False, norm="l2",
                                        stop_words="english")
        self.proj = np.random.default_rng(0).normal(size=(2 ** 12, dim)).astype(np.float32)
        self.calls = 0

    def __call__(self, texts):
        self.calls += len(texts)
        return np.asarray(self.hasher.transform(texts) @ self.proj, dtype=np.float32)

    def encode(self, texts, normalize_embeddings=True):
        return self(texts)


# --------------------------------------------------------------------------- #
# The original 1,000-movie dataset, TF-IDF only
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def legacy():
    movies = load_movies(LEGACY_PATH)
    return movies, HybridRecommender.load(movies, data_dir="/nonexistent")


def label(movies, title):
    return movies.loc[movies["Title"] == title, "Label"].iloc[0]


def test_text_only_fallback(legacy):
    movies, rec = legacy
    assert rec.describe() == {"movies": 1000, "text": 1.0}
    liked = [label(movies, "Alien"), label(movies, "The Dark Knight")]
    recs = rec.recommend(liked, top_n=10)
    assert len(recs) == 10
    assert not set(recs["Label"]) & set(liked)
    assert recs["Reason"].str.startswith("Like ").all()
    assert set(recs["Because_Of"]) <= set(liked)


def test_diversity_caps_franchise(legacy):
    movies, rec = legacy
    toy = [label(movies, "Toy Story")]
    plain = rec.recommend(toy, top_n=5, diversity=0)
    assert {"Toy Story 2", "Toy Story 3", "Toy Story 4"} <= set(plain["Title"])
    diverse = rec.recommend(toy, top_n=5, diversity=0.3)
    assert diverse["Title"].str.startswith("Toy Story").sum() == 2
    assert diverse["Title"].iloc[0].startswith("Toy Story")


def test_explains_shared_director_and_cast(legacy):
    movies, rec = legacy
    recs = rec.recommend([label(movies, "Toy Story")], top_n=3, diversity=0)
    reason = recs.loc[recs["Title"] == "Toy Story 2", "Reason"].iloc[0]
    assert "same director (John Lasseter)" in reason
    assert "Tom Hanks" in reason


def test_mask_and_disliked(legacy):
    movies, rec = legacy
    liked = [label(movies, "Alien")]
    mask = (movies["Year"].fillna(0) >= 2000).to_numpy()
    recs = rec.recommend(liked, top_n=10, mask=mask)
    assert len(recs) == 10 and (recs["Year"] >= 2000).all()

    before = rec.recommend(liked, top_n=30, diversity=0)
    disliked = [label(movies, "Aliens")]
    after = rec.recommend(liked, disliked, top_n=30, diversity=0)
    assert "Aliens" in set(before["Title"]) and "Aliens" not in set(after["Title"])
    # Films like the disliked one drop.
    assert after["Label"].tolist() != before["Label"].tolist()


def test_unknown_and_empty(legacy):
    movies, rec = legacy
    assert rec.recommend(["Not a movie (1900)"]).empty
    assert rec.recommend([label(movies, "Alien")], mask=np.zeros(len(movies), bool)).empty
    assert {"Score", "Reason", "Because_Of"} <= set(rec.recommend([]).columns)


def test_text_search_without_model(legacy):
    _, rec = legacy
    kind, _ = rec.encode_query("space")
    assert kind == "text"
    hits = rec.search("astronauts stranded in space", top_n=5)
    assert len(hits) == 5 and hits["Score"].is_monotonic_decreasing


# --------------------------------------------------------------------------- #
# A TMDB-format catalogue with embeddings and MovieLens factors
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def full(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    details = fake_details(1500)
    base = dict(tagline="", runtime=100, original_language="en", popularity=50.0,
                poster_path="/x.jpg", adult=False, imdb_id="", vote_average=7.5,
                vote_count=20000, keywords=[])
    details += [
        dict(base, id=900001, title="Signal", release_date="2016-01-01",
             genres=["Science Fiction", "Drama"], directors=["Ada Quill"], cast=["Rex Vane"],
             keywords=["linguistics", "alien contact"],
             overview="A linguist deciphers the language of visitors from another world."),
        dict(base, id=900002, title="The Tongue of Stars", release_date="2019-01-01",
             genres=["Science Fiction", "Drama"], directors=["Bo Fenn"], cast=["Ida Moss"],
             keywords=["linguistics", "alien contact"],
             overview="A translator learns to speak with an alien intelligence in orbit."),
        dict(base, id=900003, title="Pastry Wars", release_date="2012-01-01",
             genres=["Comedy"], directors=["Cy Dale"], cast=["Pam Ott"],
             overview="Two rival bakers feud over a village cake contest."),
        dict(base, id=900004, title="Unrelated Hit", release_date="2015-01-01",
             genres=["Western"], directors=["Ed Roe"], cast=["Tim Bly"],
             overview="A rancher defends his land from cattle thieves."),
    ]
    catalogue = tmp / "movies.parquet"
    bc.to_frame(details).to_parquet(catalogue, index=False)
    movies = load_movies(catalogue)

    encoder = FakeEncoder()
    arrays = build_embeddings.build(movies, encoder, "fake-model", {})
    engine.save_npz(tmp / "embeddings.npz", **arrays)

    # Ratings: fans of Signal also love Unrelated Hit (a CF-only link), everyone else is noise.
    rng = np.random.default_rng(1)
    rows = []
    for user in range(400):
        fan = user < 200
        for mid in rng.choice(np.arange(1, 1501), 25, replace=False):
            rows.append((user, int(mid), float(rng.integers(1, 6))))
        if fan:
            rows += [(user, 900001, 5.0), (user, 900004, 5.0), (user, 900003, 1.0)]
        else:
            rows += [(user, 900001, 2.0), (user, 900004, 2.0), (user, 900003, 4.5)]
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating"])
    links = pd.Series(ratings["movieId"].unique(), index=ratings["movieId"].unique())
    tmdb_ids, factors, counts = build_cf.item_factors(ratings, links, dims=16, min_item_ratings=3)
    engine.save_npz(tmp / "cf.npz", tmdb_ids=tmdb_ids, factors=factors, counts=counts)

    rec = HybridRecommender.load(movies, data_dir=tmp, encoder=encoder)
    return movies, rec, encoder, tmp


def test_loads_all_signals(full):
    movies, rec, _, _ = full
    info = rec.describe()
    assert info["emb"] == 1.0 and info["cf"] > 0.9
    assert info["model"] == "fake-model"


def test_hybrid_finds_meaning_and_cf_links(full):
    movies, rec, _, _ = full
    recs = rec.recommend(["Signal (2016)"], top_n=5)
    titles = recs["Title"].tolist()
    assert "The Tongue of Stars" in titles[:2]
    assert "Unrelated Hit" in titles  # only collaborative filtering connects these
    reason = recs.loc[recs["Title"] == "Unrelated Hit", "Reason"].iloc[0]
    assert "popular with people who liked it" in reason
    assert "Pastry Wars" not in titles


def test_retrieval_path_matches_exhaustive(full, monkeypatch):
    movies, rec, _, _ = full
    exact = rec.recommend(["Signal (2016)"], top_n=8, diversity=0)
    monkeypatch.setattr(engine, "EXACT_LIMIT", 10)
    monkeypatch.setattr(engine, "RETRIEVE_PER_SEED", 200)
    retrieved = rec.recommend(["Signal (2016)"], top_n=8, diversity=0)
    assert retrieved["Title"].tolist()[:3] == exact["Title"].tolist()[:3]


def test_semantic_search(full):
    _, rec, _, _ = full
    kind, vec = rec.encode_query("alien language")
    assert kind == "emb" and np.isclose(np.linalg.norm(vec), 1, atol=1e-4)
    hits = rec.search("a linguist talks to aliens", top_n=3)
    assert {"Signal", "The Tongue of Stars"} & set(hits["Title"])


def test_incremental_embedding_rebuild(full):
    movies, _, _, tmp = full
    previous = build_embeddings.load_previous(tmp / "embeddings.npz", "fake-model")
    changed = movies.copy()
    changed.loc[changed["Title"] == "Pastry Wars", "Overview"] = "A brand new plot."
    encoder = FakeEncoder()
    arrays = build_embeddings.build(changed, encoder, "fake-model", previous)
    assert encoder.calls == 1
    assert len(arrays["keys"]) == len(movies)
    assert build_embeddings.load_previous(tmp / "embeddings.npz", "other-model") == {}


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def test_numpy_and_faiss_indexes_agree():
    pytest.importorskip("faiss")
    vectors = engine._normalise(np.random.default_rng(0).normal(size=(500, 16)))
    queries = vectors[:3]
    s1, i1 = VectorIndex(vectors, use_faiss=False).search(queries, 10)
    s2, i2 = VectorIndex(vectors, use_faiss=True).search(queries, 10)
    assert (i1 == i2).all() and np.allclose(s1, s2, atol=1e-5)
    assert (i1[:, 0] == [0, 1, 2]).all()


def test_mmr_trades_relevance_for_novelty():
    rel = np.array([1.0, 0.99, 0.5])
    sim = np.array([[1, 0.99, 0], [0.99, 1, 0], [0, 0, 1]])
    assert mmr(rel, sim, 2, diversity=0) == [0, 1]
    assert mmr(rel, sim, 2, diversity=0.5) == [0, 2]
    assert mmr(rel, np.eye(3), 3, 0.0, groups=["a", "a", "a"], max_per_group=1) == [0, 1, 2]


def test_franchise_key():
    assert franchise_key("Toy Story 3") == franchise_key("Toy Story")
    assert franchise_key("The Godfather: Part II") == franchise_key("The Godfather")
    assert franchise_key("Rocky IV") == "rocky"
    assert franchise_key("Alien") != franchise_key("Arrival")


def test_each_liked_movie_gets_picks(legacy):
    movies, rec = legacy
    liked = [label(movies, "The Dark Knight"), label(movies, "La La Land")]
    recs = rec.recommend(liked, top_n=10)
    counts = recs["Because_Of"].value_counts()
    assert set(counts.index) == set(liked) and counts.min() >= 3


def test_franchise_groups_merge_spinoffs():
    keys = np.array(["toy story", "toy story of terror", "toy story that time forgot", "cars"])
    groups = franchise_groups(keys)
    assert list(groups) == ["toy story"] * 3 + ["cars"]
    assert franchise_groups(np.array(["toy story that time forgot"]), ["toy story"])[0] == "toy story"


def test_shorts_only_for_short_seeds(legacy):
    movies, _ = legacy
    movies = movies.assign(Runtime=np.where(movies["Title"] == "Toy Story 2", 22, 100))
    rec = HybridRecommender.load(movies, data_dir="/nonexistent")
    recs = rec.recommend([label(movies, "Toy Story")], top_n=10)
    assert "Toy Story 2" not in set(recs["Title"])


def test_keyword_hits_dont_drown_meaning(full):
    _, rec, _, _ = full
    # "cake" is a rare exact word in one plot; the rest of the query is about meaning.
    hits = rec.search("cake linguist deciphers alien language translator orbit", top_n=3)
    assert {"Signal", "The Tongue of Stars"} <= set(hits["Title"])
