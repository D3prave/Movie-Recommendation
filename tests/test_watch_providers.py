import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from watch_providers import WatchProviders, streaming_check  # noqa: E402

MOVIE = {"results": {
    "PL": {"link": "https://www.themoviedb.org/movie/1/watch?locale=PL",
           "flatrate": [{"provider_name": "Max", "display_priority": 2},
                        {"provider_name": "Netflix", "display_priority": 1}],
           "rent": [{"provider_name": "Apple TV", "display_priority": 1}]},
    "US": {"buy": [{"provider_name": "Apple TV", "display_priority": 1}]},
}}


class FakeResponse:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self.data


class FakeSession:
    def __init__(self):
        self.headers, self.calls = {}, []

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        if url.endswith("/movie/1/watch/providers"):
            return FakeResponse(MOVIE)
        if url.endswith("/watch/providers/movie"):
            return FakeResponse({"results": [
                {"provider_name": "Max", "display_priorities": {"PL": 3}},
                {"provider_name": "Netflix", "display_priorities": {"PL": 1}},
            ]})
        return FakeResponse({}, 500)


def client():
    return WatchProviders("abc", session=FakeSession())


def test_offers_by_region_sorted_and_cached():
    c = client()
    pl = c.for_movie(1, "PL")
    assert pl["flatrate"] == ["Netflix", "Max"] and pl["rent"] == ["Apple TV"]
    assert c.for_movie(1, "US")["buy"] == ["Apple TV"]
    assert c.for_movie(1, "DE") == {}
    assert len(c.session.calls) == 1  # one call covers every region


def test_failures_return_none_and_are_retried_later(monkeypatch):
    import watch_providers
    c = client()
    assert c.for_movie(2, "PL") is None
    assert c.for_movie(2, "PL") is None
    assert len(c.session.calls) == 1  # not retried straight away
    monkeypatch.setattr(watch_providers, "FAILURE_CACHE_SECONDS", -1)
    assert c.for_movie(2, "PL") is None
    assert len(c.session.calls) == 2


def test_streams_on_counts_subscription_not_rent():
    c = client()
    assert c.streams_on(1, ["Netflix"], "PL")
    assert not c.streams_on(1, ["Apple TV"], "PL")
    assert not c.streams_on(1, ["Apple TV"], "US")


def test_services_and_check():
    c = client()
    assert c.services("PL") == ["Netflix", "Max"]
    check = streaming_check(c, ["Max"], "PL")
    assert check(pd.Series({"TMDB_ID": 1}))
    assert not check(pd.Series({"TMDB_ID": pd.NA}))


def test_v4_token_goes_in_header():
    c = WatchProviders("eyJhbGciOi", session=FakeSession())
    assert c.session.headers["Authorization"].startswith("Bearer ") and not c.params
