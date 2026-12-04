"""End-to-end tests for build_catalogue.py's full build and --refresh, against a fake TMDB."""

import datetime as dt
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import build_catalogue as bc  # noqa: E402


class FakeTMDB:
    """A tiny in-memory TMDB: discover, details and changes endpoints."""

    def __init__(self, n=50):
        self.movies = {i: self._movie(i, votes=1000 - i) for i in range(1, n + 1)}
        self.changed: set[int] = set()
        self.calls: list[tuple[str, dict]] = []

    @staticmethod
    def _movie(i, votes, title=None):
        return {
            "id": i, "title": title or f"Movie {i}", "release_date": f"{1990 + i % 30}-06-01",
            "genres": [{"name": "Drama"}], "overview": f"Plot of movie {i}.",
            "credits": {"cast": [{"name": f"Actor {i}", "order": 0}],
                        "crew": [{"name": f"Director {i}", "job": "Director"}]},
            "keywords": {"keywords": [{"name": "kw"}]},
            "vote_average": 7.0, "vote_count": votes, "popularity": 1.0,
        }

    def get(self, path, **params):
        self.calls.append((path, params))
        if path == "/discover/movie":
            gte = params.get("primary_release_date.gte", "0000")
            lte = params.get("primary_release_date.lte", "9999")
            hits = sorted(
                (m for m in self.movies.values()
                 if gte <= m["release_date"] <= lte and m["vote_count"] >= params["vote_count.gte"]),
                key=lambda m: -m["vote_count"])
            page = params["page"]
            return {"total_pages": -(-len(hits) // 20),
                    "results": [{"id": m["id"]} for m in hits[(page - 1) * 20:page * 20]]}
        if path == "/movie/changes":
            return {"total_pages": 1, "results": [{"id": i, "adult": False} for i in sorted(self.changed)]}
        if path.startswith("/movie/"):
            return self.movies.get(int(path.rsplit("/", 1)[1]))
        raise AssertionError(path)

    def detail_fetches(self):
        return [p for p, _ in self.calls if p.startswith("/movie/") and p != "/movie/changes"]


@pytest.fixture
def dirs(tmp_path):
    return ["--cache-dir", str(tmp_path / "cache"), "--out", str(tmp_path / "movies.parquet"),
            "--first-year", "2015", "--workers", "2"], tmp_path


def test_full_build_then_refresh(dirs):
    args, tmp = dirs
    tmdb = FakeTMDB(50)
    bc.main(args + ["--min-votes", "960"], client=tmdb)  # movies 1..40
    first = pd.read_parquet(tmp / "movies.parquet")
    assert len(first) == 40
    state = json.loads((tmp / "cache" / bc.STATE_FILE).read_text())
    assert state["last_build"] == dt.date.today().isoformat()

    # Between runs: one movie edited, one gains votes, one new release, one deleted.
    tmdb.movies[5]["title"] = "Movie 5 (Director's Cut)"
    tmdb.changed = {5, 49}  # 49 is below the threshold, so it must be ignored
    tmdb.movies[2]["vote_count"] = 5000
    tmdb.movies[51] = FakeTMDB._movie(51, votes=2000, title="Brand New")
    del tmdb.movies[40]
    tmdb.calls.clear()

    bc.main(args + ["--min-votes", "960", "--refresh", "--stale-batch", "3"], client=tmdb)
    after = pd.read_parquet(tmp / "movies.parquet").set_index("tmdb_id")

    assert "Brand New" in set(after["title"])
    assert 40 not in after.index
    assert after.loc[5, "title"] == "Movie 5 (Director's Cut)"
    assert 49 not in after.index
    # Only new, edited and the stalest few are fetched, not the whole catalogue.
    fetched = tmdb.detail_fetches()
    assert "/movie/51" in fetched and "/movie/5" in fetched
    assert len(fetched) <= 1 + 1 + 3
    assert ("/movie/changes" in [p for p, _ in tmdb.calls])

    # The cache is compacted to one line per movie.
    lines = (tmp / "cache" / "details.jsonl").read_text().splitlines()
    assert len(lines) == len({json.loads(line)["id"] for line in lines})
    assert json.loads((tmp / "cache" / bc.STATE_FILE).read_text())["last_refresh"]


def test_repeated_refreshes_cycle_through_catalogue(dirs):
    args, tmp = dirs
    tmdb = FakeTMDB(30)
    bc.main(args + ["--min-votes", "0"], client=tmdb)
    seen = set()
    for _ in range(3):
        tmdb.calls.clear()
        bc.main(args + ["--min-votes", "0", "--refresh", "--stale-batch", "10"], client=tmdb)
        seen |= set(tmdb.detail_fetches())
    assert len(seen) == 30  # 3 runs x 10 stalest covers every movie once


def test_stalest_prefers_untimestamped_and_oldest():
    cache = {1: {"fetched_at": 300.0}, 2: {}, 3: {"fetched_at": 100.0}, 4: {"fetched_at": 200.0}}
    assert bc.stalest(cache, [1, 2, 3, 4, 5], 2) == {2, 3}


def test_changed_ids_splits_into_14_day_windows():
    class Client:
        def __init__(self):
            self.windows = []

        def get(self, path, **params):
            self.windows.append((params["start_date"], params["end_date"]))
            return {"total_pages": 1, "results": [{"id": len(self.windows)}, {"id": 99, "adult": True}]}

    c = Client()
    ids = bc.changed_ids(c, dt.date(2026, 1, 1), dt.date(2026, 1, 31))
    assert c.windows == [("2026-01-01", "2026-01-14"), ("2026-01-15", "2026-01-28"),
                         ("2026-01-29", "2026-01-31")]
    assert ids == {1, 2, 3}


def test_write_catalogue_is_atomic(tmp_path):
    out = tmp_path / "movies.parquet"
    bc.write_catalogue(pd.DataFrame({"a": [1]}), out)
    assert out.exists() and not list(tmp_path.glob("*.tmp"))
