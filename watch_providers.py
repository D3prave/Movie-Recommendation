"""Where to stream a movie, from TMDB's watch-provider data (supplied by JustWatch).

TMDB's terms ask apps that show this data to credit JustWatch; the app does so
under every "where to watch" line.

Lookups are cached in memory for a day. The class is thread-safe and has no
Streamlit dependency, so the app can check many candidates in parallel.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

API_ROOT = "https://api.themoviedb.org/3"
LOGO_BASE_URL = "https://image.tmdb.org/t/p/w45"
DEFAULT_REGION = os.getenv("TMDB_REGION", "US")
CACHE_SECONDS = 24 * 3600
FAILURE_CACHE_SECONDS = 300  # don't retry a failed lookup on every rerun

# Kinds of offer that count as "streaming" for the filter. Rent and buy are shown but not filtered on.
STREAM_KINDS = ("flatrate", "free", "ads")


class WatchProviders:
    def __init__(self, api_key, session=None, cache_seconds=CACHE_SECONDS):
        self.session = session or requests.Session()
        self.params = {}
        if api_key.startswith("eyJ"):  # a v4 read access token
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        else:
            self.params["api_key"] = api_key
        self.cache_seconds = cache_seconds
        self._cache: dict = {}
        self._lock = threading.Lock()

    def _get(self, path, **params):
        try:
            r = self.session.get(f"{API_ROOT}{path}", params={**self.params, **params}, timeout=8)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            return None

    def _cached(self, key, fetch):
        now = time.time()
        with self._lock:
            hit = self._cache.get(key)
            if hit:
                ttl = self.cache_seconds if hit[1] is not None else FAILURE_CACHE_SECONDS
                if now - hit[0] < ttl:
                    return hit[1]
        value = fetch()
        with self._lock:
            self._cache[key] = (now, value)
        return value

    def for_movie(self, tmdb_id, region=DEFAULT_REGION):
        """{"link": url, "flatrate": [names], "rent": [...], "buy": [...], ...} for one region.

        Empty dict if TMDB has no offers there; None if the lookup failed.
        """
        data = self._cached(("movie", int(tmdb_id)),
                            lambda: self._get(f"/movie/{int(tmdb_id)}/watch/providers"))
        if data is None:
            return None
        offers = (data.get("results") or {}).get(region) or {}
        out = {"link": offers.get("link")}
        for kind in ("flatrate", "free", "ads", "rent", "buy"):
            items = sorted(offers.get(kind) or [], key=lambda p: p.get("display_priority", 999))
            out[kind] = [p["provider_name"] for p in items if p.get("provider_name")]
        return out if any(out[k] for k in out if k != "link") else {}

    def streams_on(self, tmdb_id, services, region=DEFAULT_REGION):
        """True if the movie streams (subscription, free or with ads) on any of `services`."""
        offers = self.for_movie(tmdb_id, region)
        if not offers:
            return False
        available = {name for kind in STREAM_KINDS for name in offers.get(kind, [])}
        return bool(available & set(services))

    def prefetch(self, tmdb_ids, workers=8):
        """Warm the cache for many movies at once."""
        ids = [int(i) for i in tmdb_ids if i is not None]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda i: self.for_movie(i), ids))

    def services(self, region=DEFAULT_REGION, limit=40):
        """Streaming services in a region, most popular first."""
        data = self._cached(("services", region),
                            lambda: self._get("/watch/providers/movie", watch_region=region))
        if not data:
            return []
        items = data.get("results") or []
        items.sort(key=lambda p: (p.get("display_priorities") or {}).get(region,
                                                                          p.get("display_priority", 999)))
        return [p["provider_name"] for p in items[:limit] if p.get("provider_name")]

    def regions(self):
        """[(code, name)] of countries TMDB has offers for."""
        data = self._cached(("regions",), lambda: self._get("/watch/providers/regions"))
        items = (data or {}).get("results") or []
        return sorted(((r["iso_3166_1"], r.get("english_name") or r["iso_3166_1"]) for r in items),
                      key=lambda r: r[1])


def streaming_check(client, services, region=DEFAULT_REGION):
    """A `row -> bool` for features.pick_top(): does this movie stream on one of `services`?"""
    def check(row):
        tmdb_id = row.get("TMDB_ID")
        if tmdb_id is None or pd.isna(tmdb_id):
            return False
        try:
            return client.streams_on(int(tmdb_id), services, region)
        except (TypeError, ValueError):
            return False

    def prefetch(rows):
        client.prefetch(rows["TMDB_ID"].dropna())

    check.prefetch = prefetch
    return check
