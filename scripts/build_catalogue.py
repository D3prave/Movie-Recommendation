"""Build the movie catalogue from the TMDB API.

Usage:
    python scripts/build_catalogue.py                  # ~all movies with >= 100 votes
    python scripts/build_catalogue.py --min-votes 300  # smaller, better-known set
    python scripts/build_catalogue.py --max-movies 2000  # quick test build
    python scripts/build_catalogue.py --refresh        # incremental update

Reads TMDB_API_KEY from the environment or from a .env file (a v3 API key or
a v4 read access token both work). Never commit the key.

The run is resumable: raw API responses are cached under data/cache/, so an
interrupted build picks up where it stopped.

--refresh updates an existing build in a few minutes instead of starting over:
it re-runs discovery (so new releases and films that crossed the vote
threshold join), re-fetches movies TMDB reports as edited since the last
refresh, and re-fetches the --stale-batch movies whose cached details are
oldest, so ratings and vote counts stay current. Run it daily and the whole
catalogue cycles in under a month. scripts/refresh_catalogue.sh wraps it for
launchd or cron; see the README.

Output: data/movies.parquet, one row per movie, which streamlit_app.py loads.

Data and posters come from TMDB. This product uses the TMDB API but is not
endorsed or certified by TMDB.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

API_ROOT = "https://api.themoviedb.org/3"
ROOT = Path(__file__).resolve().parent.parent
DISCOVER_PAGE_CAP = 500  # TMDB never returns more than 500 pages per query
CHANGES_MAX_DAYS = 14  # /movie/changes accepts at most a 14-day window
STATE_FILE = "refresh_state.json"

CATALOGUE_COLUMNS = [
    "tmdb_id", "imdb_id", "title", "year", "release_date", "genres",
    "overview", "tagline", "director", "cast", "keywords", "runtime",
    "original_language", "vote_average", "vote_count", "popularity",
    "poster_path",
]


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class RateLimiter:
    """Simple thread-safe limiter: at most `rate` calls per second."""

    def __init__(self, rate: float):
        self.interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            if self.next_time > now:
                time.sleep(self.next_time - now)
                now = self.next_time
            self.next_time = now + self.interval


class TMDBClient:
    def __init__(self, api_key: str, rate: float = 35.0):
        self.session = requests.Session()
        self.params: dict[str, str] = {}
        if api_key.startswith("eyJ"):  # v4 read access token (a JWT)
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        else:
            self.params["api_key"] = api_key
        self.limiter = RateLimiter(rate)

    def get(self, path: str, **params) -> dict | None:
        for attempt in range(6):
            self.limiter.wait()
            try:
                r = self.session.get(
                    f"{API_ROOT}{path}", params={**self.params, **params}, timeout=20
                )
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            if r.status_code == 401:
                sys.exit("TMDB rejected the API key (401). Check TMDB_API_KEY.")
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(float(r.headers.get("Retry-After", 2 ** attempt)))
                continue
            r.raise_for_status()
        raise RuntimeError(f"Giving up on {path} after repeated failures")


# --------------------------------------------------------------------------- #
# Step 1: discover which movies to include
# --------------------------------------------------------------------------- #
def _discover_window(client: TMDBClient, min_votes: int, gte: str, lte: str) -> list[int]:
    base = {
        "sort_by": "vote_count.desc",
        "vote_count.gte": min_votes,
        "include_adult": "false",
        "include_video": "false",
        "primary_release_date.gte": gte,
        "primary_release_date.lte": lte,
    }
    first = client.get("/discover/movie", page=1, **base) or {}
    total_pages = first.get("total_pages", 0)
    if total_pages > DISCOVER_PAGE_CAP and gte != lte:
        # Too many results for one query: split the date window in half.
        start, end = dt.date.fromisoformat(gte), dt.date.fromisoformat(lte)
        mid = start + (end - start) / 2
        return _discover_window(client, min_votes, gte, mid.isoformat()) + _discover_window(
            client, min_votes, (mid + dt.timedelta(days=1)).isoformat(), lte
        )
    ids = [m["id"] for m in first.get("results", [])]
    for page in range(2, min(total_pages, DISCOVER_PAGE_CAP) + 1):
        data = client.get("/discover/movie", page=page, **base) or {}
        ids.extend(m["id"] for m in data.get("results", []))
    return ids


def discover_ids(client: TMDBClient, min_votes: int, first_year: int) -> list[int]:
    this_year = dt.date.today().year
    windows = [("1870-01-01", f"{first_year - 1}-12-31")] + [
        (f"{y}-01-01", f"{y}-12-31") for y in range(first_year, this_year + 1)
    ]
    seen: dict[int, None] = {}
    for gte, lte in windows:
        for mid in _discover_window(client, min_votes, gte, lte):
            seen.setdefault(mid, None)
        print(f"  discovered {len(seen):>6} movies (through {lte[:4]})", end="\r", flush=True)
    print()
    return list(seen)


# --------------------------------------------------------------------------- #
# Step 2: fetch details (cached, resumable)
# --------------------------------------------------------------------------- #
def load_cache(path: Path) -> dict[int, dict]:
    cache: dict[int, dict] = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by an interrupted run
                cache[item["id"]] = item
    return cache


def fetch_details(
    client: TMDBClient,
    ids: list[int],
    cache_path: Path,
    workers: int,
    refetch: set[int] | None = None,
    cache: dict[int, dict] | None = None,
) -> dict[int, dict]:
    """Fetch details for ids not yet cached, plus any in `refetch`.

    New results are appended to the cache file; when an id appears twice the
    later line wins, so a re-fetch simply supersedes the old entry.
    """
    if cache is None:
        cache = load_cache(cache_path)
    refetch = refetch or set()
    todo = [i for i in ids if i not in cache or i in refetch]
    print(f"Details: {len(ids) - len(todo)} cached, {len(todo)} to fetch")
    if not todo:
        return cache
    lock = threading.Lock()
    now = time.time()
    with cache_path.open("a") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(client.get, f"/movie/{mid}", append_to_response="credits,keywords"): mid
            for mid in todo
        }
        for n, fut in enumerate(as_completed(futures), 1):
            item = fut.result()
            mid = futures[fut]
            with lock:
                if item:
                    slim = slim_details(item)
                    slim["fetched_at"] = now
                    out.write(json.dumps(slim) + "\n")
                    cache[slim["id"]] = slim
                elif mid in cache:
                    # TMDB returned 404: the movie was deleted or merged.
                    cache.pop(mid)
            if n % 200 == 0 or n == len(todo):
                out.flush()
                print(f"  fetched {n}/{len(todo)}", end="\r", flush=True)
    print()
    return cache


def compact_cache(cache: dict[int, dict], cache_path: Path) -> None:
    """Rewrite the cache with one line per movie, dropping superseded entries."""
    tmp = cache_path.with_suffix(".tmp")
    with tmp.open("w") as out:
        for item in cache.values():
            out.write(json.dumps(item) + "\n")
    tmp.replace(cache_path)


# --------------------------------------------------------------------------- #
# Incremental refresh
# --------------------------------------------------------------------------- #
def changed_ids(client: TMDBClient, since: dt.date, until: dt.date) -> set[int]:
    """Ids of movies TMDB reports as edited between two dates (inclusive)."""
    ids: set[int] = set()
    start = since
    while start <= until:
        end = min(start + dt.timedelta(days=CHANGES_MAX_DAYS - 1), until)
        page, total = 1, 1
        while page <= total:
            data = client.get("/movie/changes", start_date=start.isoformat(),
                              end_date=end.isoformat(), page=page) or {}
            ids.update(r["id"] for r in data.get("results", []) if not r.get("adult"))
            total = min(data.get("total_pages", 0), DISCOVER_PAGE_CAP)
            page += 1
        start = end + dt.timedelta(days=1)
    return ids


def stalest(cache: dict[int, dict], ids: list[int], n: int) -> set[int]:
    """The n ids whose cached details are oldest. Entries from before refresh
    support have no timestamp and count as oldest."""
    cached = [i for i in ids if i in cache]
    cached.sort(key=lambda i: cache[i].get("fetched_at", 0.0))
    return set(cached[:n])


def plan_refresh(
    client: TMDBClient,
    ids: list[int],
    cache: dict[int, dict],
    last_refresh: dt.date | None,
    stale_batch: int,
    today: dt.date | None = None,
) -> set[int]:
    """Which already-cached ids to re-fetch. New ids are fetched anyway."""
    today = today or dt.date.today()
    wanted = set(ids)
    refetch: set[int] = set()
    if last_refresh is not None:
        # TMDB keeps change history for a limited time; cap the look-back.
        since = max(last_refresh, today - dt.timedelta(days=90))
        edited = changed_ids(client, since, today) & wanted
        print(f"TMDB reports {len(edited)} catalogue movies edited since {since}")
        refetch |= {i for i in edited if i in cache}
    refetch |= stalest(cache, [i for i in ids if i not in refetch], stale_batch)
    return refetch


def read_state(cache_dir: Path) -> dict:
    path = cache_dir / STATE_FILE
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_state(cache_dir: Path, **state) -> None:
    (cache_dir / STATE_FILE).write_text(json.dumps(state, indent=2))


def write_catalogue(df: pd.DataFrame, out: Path) -> None:
    """Write via a temp file so a running app never reads a half-written catalogue."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(out)


def slim_details(item: dict) -> dict:
    """Keep only what the app uses, so the cache stays small."""
    credits = item.get("credits") or {}
    cast = sorted(credits.get("cast") or [], key=lambda c: c.get("order", 999))
    directors = [c["name"] for c in credits.get("crew") or [] if c.get("job") == "Director"]
    return {
        "id": item["id"],
        "imdb_id": item.get("imdb_id"),
        "title": item.get("title"),
        "release_date": item.get("release_date"),
        "genres": [g["name"] for g in item.get("genres") or []],
        "overview": item.get("overview") or "",
        "tagline": item.get("tagline") or "",
        "directors": directors,
        "cast": [c["name"] for c in cast[:6]],
        "keywords": [k["name"] for k in (item.get("keywords") or {}).get("keywords") or []],
        "runtime": item.get("runtime"),
        "original_language": item.get("original_language"),
        "vote_average": item.get("vote_average"),
        "vote_count": item.get("vote_count"),
        "popularity": item.get("popularity"),
        "poster_path": item.get("poster_path"),
        "adult": item.get("adult", False),
    }


# --------------------------------------------------------------------------- #
# Step 3: write the catalogue
# --------------------------------------------------------------------------- #
def to_frame(details: list[dict]) -> pd.DataFrame:
    rows = []
    for d in details:
        if d.get("adult") or not d.get("title"):
            continue
        date = d.get("release_date") or ""
        rows.append({
            "tmdb_id": d["id"],
            "imdb_id": d.get("imdb_id") or "",
            "title": d["title"],
            "year": int(date[:4]) if date[:4].isdigit() else pd.NA,
            "release_date": date,
            "genres": "|".join(d["genres"]),
            "overview": d["overview"],
            "tagline": d["tagline"],
            "director": "|".join(d["directors"]),
            "cast": "|".join(d["cast"]),
            "keywords": "|".join(d["keywords"]),
            "runtime": d.get("runtime") or pd.NA,
            "original_language": d.get("original_language") or "",
            "vote_average": d.get("vote_average") or 0.0,
            "vote_count": d.get("vote_count") or 0,
            "popularity": d.get("popularity") or 0.0,
            "poster_path": d.get("poster_path") or "",
        })
    df = pd.DataFrame(rows, columns=CATALOGUE_COLUMNS)
    df["year"] = df["year"].astype("Int16")
    df["runtime"] = df["runtime"].astype("Int16")
    df["vote_count"] = df["vote_count"].astype("int32")
    return df.sort_values("vote_count", ascending=False, ignore_index=True)


def read_api_key() -> str | None:
    key = os.getenv("TMDB_API_KEY")
    if not key:
        try:
            from dotenv import load_dotenv

            load_dotenv(ROOT / ".env")
            key = os.getenv("TMDB_API_KEY")
        except ImportError:
            pass
    if key:
        key = key.strip().strip("'\"")
    return key if key and key != "Your_API_Key" else None


def main(argv: list[str] | None = None, client: TMDBClient | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-votes", type=int, default=100,
                   help="only include movies with at least this many TMDB votes (default 100)")
    p.add_argument("--max-movies", type=int, default=None,
                   help="keep only the N most-voted movies (handy for a quick test build)")
    p.add_argument("--first-year", type=int, default=1920,
                   help="query year by year from here; older films are fetched in one batch")
    p.add_argument("--refresh", action="store_true",
                   help="update an existing build: rediscover, re-fetch edited and stale movies")
    p.add_argument("--stale-batch", type=int, default=1000,
                   help="with --refresh, also re-fetch this many least recently fetched movies")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rate", type=float, default=35.0, help="max requests per second")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "cache")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "movies.parquet")
    args = p.parse_args(argv)

    if client is None:
        api_key = read_api_key()
        if not api_key:
            sys.exit("Set TMDB_API_KEY in the environment or in .env (see .env.example).")
        client = TMDBClient(api_key, rate=args.rate)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    started = dt.date.today()

    ids_path = args.cache_dir / f"ids_minvotes{args.min_votes}.json"
    if ids_path.exists() and not args.refresh:
        ids = json.loads(ids_path.read_text())
        print(f"Using {len(ids)} cached movie ids from {ids_path.name}")
    else:
        print(f"Discovering movies with >= {args.min_votes} votes...")
        ids = discover_ids(client, args.min_votes, args.first_year)
        ids_path.write_text(json.dumps(ids))
    if args.max_movies:
        ids = ids_for_top(client, ids, args.max_movies)

    details_path = args.cache_dir / "details.jsonl"
    cache = load_cache(details_path)
    refetch: set[int] = set()
    if args.refresh:
        state = read_state(args.cache_dir)
        last = state.get("last_refresh") or state.get("last_build")
        last_date = dt.date.fromisoformat(last) if last else None
        new = sum(1 for i in ids if i not in cache)
        refetch = plan_refresh(client, ids, cache, last_date, args.stale_batch, today=started)
        print(f"Refresh: {new} new movies, {len(refetch)} to re-fetch")

    details = fetch_details(client, ids, details_path, args.workers, refetch=refetch, cache=cache)
    if args.refresh:
        compact_cache(details, details_path)
    df = to_frame([details[i] for i in ids if i in details])
    write_catalogue(df, args.out)
    key = "last_refresh" if args.refresh else "last_build"
    write_state(args.cache_dir, **{**read_state(args.cache_dir), key: started.isoformat(),
                                   "movies": len(df), "min_votes": args.min_votes})
    size_mb = args.out.stat().st_size / 1e6
    try:
        shown = args.out.relative_to(ROOT)
    except ValueError:
        shown = args.out
    print(f"Wrote {len(df)} movies to {shown} ({size_mb:.1f} MB)")


def ids_for_top(client: TMDBClient, ids: list[int], n: int) -> list[int]:
    """Discovery is ordered by year, so for a capped build take the most-voted overall."""
    top: list[int] = []
    page = 1
    while len(top) < n and page <= DISCOVER_PAGE_CAP:
        data = client.get("/discover/movie", page=page, sort_by="vote_count.desc",
                          include_adult="false") or {}
        top.extend(m["id"] for m in data.get("results", []))
        if page >= data.get("total_pages", 0):
            break
        page += 1
    wanted = set(ids)
    return [i for i in top if i in wanted][:n]


if __name__ == "__main__":
    main()
