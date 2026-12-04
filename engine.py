"""Hybrid recommender: sentence embeddings + TF-IDF + collaborative filtering.

Three signals score each candidate against the movies the user liked:

* ``emb``  meaning of the plot, genres, cast and director, from a sentence
  embedding model (precomputed by scripts/build_embeddings.py).
* ``text`` exact overlaps (same director, same actors, shared keywords),
  from the TF-IDF model in recommender.py. Always available.
* ``cf``   "people who liked X also liked Y", from item factors learned on
  MovieLens ratings (precomputed by scripts/build_cf.py).

Missing files are fine: the recommender uses whatever signals exist, and with
none of the optional files it is a TF-IDF recommender like before.

Candidates come from a vector index (FAISS when installed, NumPy otherwise),
are scored exactly, then reranked for diversity (maximal marginal relevance)
so the list isn't all sequels. Each pick carries a short explanation.

Typical use::

    movies = load_movies()
    rec = HybridRecommender.load(movies)
    rec.recommend(["Arrival (2016)"], top_n=10)       # rows + Score + Reason
    rec.search("slow-burn sci-fi about language")     # free-text search
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from recommender import ROOT, fit_tfidf, quality_scores

DATA_DIR = ROOT / "data"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npz"
CF_PATH = DATA_DIR / "cf.npz"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Some retrieval models expect an instruction in front of search queries (not documents).
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "intfloat/e5-base-v2": "query: ",
    "intfloat/e5-large-v2": "query: ",
}
DOC_PREFIXES = {"intfloat/e5-base-v2": "passage: ", "intfloat/e5-large-v2": "passage: "}

# Relative weight of each signal in the final score (signals are z-scored first).
DEFAULT_WEIGHTS = {"emb": 0.45, "text": 0.30, "cf": 0.25}
# Signals are scaled so a seed's median candidate scores 0 and its best match 1.
QUALITY_BOOST = 0.08      # the best-rated film gets +0.08
POPULARITY_BOOST = 0.12   # the most-voted film gets +0.12 (log scale), so obscure
                          # near-duplicates don't crowd out the films people know
SHORT_FILM_MINUTES = 40   # with a Runtime column, shorts only appear for short seeds
DISLIKE_PENALTY = 0.6     # how strongly similarity to a disliked film counts against
SEARCH_TEXT_WEIGHT = 0.15  # keyword share of free-text search when embeddings exist
# TMDB tags tone with keywords like "bold" or "complex"; they read oddly as "themes".
TONE_KEYWORDS = frozenset("""
admiring adoring amused angry anxious appreciative approving audacious awestruck bold
cautionary celebratory cheerful complex compassionate critical defiant dignified
disheartening dramatic earnest empathetic enchant exhilarated familiar frantic hopeful
horrified incredulous inspirational intense joyful joyous loving melancholy mean
playful provocative reflective respectful sad sarcastic satirical sentimental somber
suspenseful sympathetic tense thoughtful thrilling tragic vibrant whimsical witty
""".split())
RETRIEVE_PER_SEED = 300   # candidates fetched from each index per liked movie
EXACT_LIMIT = 30_000      # filtered sets up to this size are scored exhaustively


# --------------------------------------------------------------------------- #
# Keys and text
# --------------------------------------------------------------------------- #
def movie_keys(movies: pd.DataFrame) -> np.ndarray:
    """Stable per-movie key used to line precomputed vectors up with catalogue rows."""
    tmdb = movies["TMDB_ID"] if "TMDB_ID" in movies else pd.Series(pd.NA, index=movies.index)
    by_id = "tmdb:" + tmdb.astype("string")
    by_label = "label:" + movies["Label"].astype("string")
    return by_id.fillna(by_label).to_numpy(dtype=object)


def _split(value) -> list[str]:
    if not isinstance(value, str) or not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def embedding_text(row) -> str:
    """The document the sentence model embeds for one movie."""
    parts = [str(row["Title"]) + "."]
    if _split(row["Genre"]):
        parts.append("Genres: " + ", ".join(_split(row["Genre"])) + ".")
    if _split(row["Director"]):
        parts.append("Directed by " + ", ".join(_split(row["Director"])[:2]) + ".")
    if _split(row["Stars"]):
        parts.append("Starring " + ", ".join(_split(row["Stars"])[:4]) + ".")
    if _split(row.get("Keywords", "")):
        parts.append("Themes: " + ", ".join(_split(row["Keywords"])[:12]) + ".")
    parts.append(str(row["Overview"]))
    return " ".join(parts)


def embedding_texts(movies: pd.DataFrame) -> list[str]:
    return [embedding_text(row) for _, row in movies.iterrows()]


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


# --------------------------------------------------------------------------- #
# Vector index
# --------------------------------------------------------------------------- #
def _faiss():
    try:
        import faiss  # type: ignore
    except ImportError:
        return None
    return faiss


class VectorIndex:
    """Inner-product nearest neighbours over unit vectors.

    Uses FAISS when it is installed (exact flat index, or HNSW above
    ``hnsw_above`` vectors) and plain NumPy otherwise.
    """

    def __init__(self, vectors: np.ndarray, use_faiss: bool | None = None,
                 hnsw_above: int = 250_000):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss = _faiss() if use_faiss is not False else None
        if use_faiss and faiss is None:
            raise ImportError("faiss is not installed: pip install faiss-cpu")
        self.index = None
        if faiss is not None and len(self.vectors):
            dim = self.vectors.shape[1]
            if len(self.vectors) > hnsw_above:
                self.index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
                self.index.hnsw.efSearch = 128
            else:
                self.index = faiss.IndexFlatIP(dim)
            self.index.add(self.vectors)

    @property
    def backend(self) -> str:
        return "faiss" if self.index is not None else "numpy"

    def __len__(self):
        return len(self.vectors)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-k (scores, row ids) for each query row."""
        queries = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        k = min(k, len(self.vectors))
        if k <= 0:
            empty = np.empty((len(queries), 0))
            return empty, empty.astype(int)
        if self.index is not None:
            scores, ids = self.index.search(queries, k)
            return scores, ids
        sims = queries @ self.vectors.T
        ids = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part = np.take_along_axis(sims, ids, axis=1)
        order = np.argsort(-part, axis=1, kind="stable")
        return np.take_along_axis(part, order, axis=1), np.take_along_axis(ids, order, axis=1)

    def similarity(self, queries: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        """Exact inner products of queries with all rows (or the given rows)."""
        queries = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        target = self.vectors if rows is None else self.vectors[rows]
        return queries @ target.T


@dataclass
class DenseSignal:
    """Unit vectors for one signal, aligned with catalogue rows. Rows without data are zero."""

    vectors: np.ndarray
    present: np.ndarray
    use_faiss: bool | None = None
    index: VectorIndex = field(init=False)

    def __post_init__(self):
        self.vectors = _normalise(self.vectors)
        self.present = np.asarray(self.present, dtype=bool)
        self.index = VectorIndex(self.vectors, use_faiss=self.use_faiss)

    @property
    def coverage(self) -> float:
        return float(self.present.mean()) if len(self.present) else 0.0


def align(keys: np.ndarray, source_keys, source_vectors) -> tuple[np.ndarray, np.ndarray]:
    """Reorder precomputed vectors to match catalogue keys; unknown keys get zeros."""
    lookup = {k: i for i, k in enumerate(source_keys)}
    pos = np.array([lookup.get(k, -1) for k in keys], dtype=int)
    present = pos >= 0
    out = np.zeros((len(keys), source_vectors.shape[1]), dtype=np.float32)
    out[present] = source_vectors[pos[present]]
    return out, present


def load_embeddings(movies, path=EMBEDDINGS_PATH):
    """Returns (vectors, present, model_name), or None if not built."""
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        keys, vectors = data["keys"], data["vectors"].astype(np.float32)
        model = str(data["model"]) if "model" in data else DEFAULT_MODEL
    vectors, present = align(movie_keys(movies), keys, vectors)
    return vectors, present, model


def load_cf(movies, path=CF_PATH):
    """Returns (vectors, present), or None if not built. Keyed by TMDB id."""
    path = Path(path)
    if not path.exists() or "TMDB_ID" not in movies:
        return None
    with np.load(path, allow_pickle=False) as data:
        keys = np.array(["tmdb:" + str(int(i)) for i in data["tmdb_ids"]], dtype=object)
        vectors = data["factors"].astype(np.float32)
    return align(movie_keys(movies), keys, vectors)


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def _scale(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Rescale so the median valid value is 0 and the maximum is 1 (rows: last axis).

    Unlike a z-score this is not blown up by heavy tails: a sparse keyword
    signal where most movies score 0 can't drown out a dense semantic one.
    Invalid entries become 0 (no evidence either way).
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    out = np.zeros_like(values)
    if valid.sum() == 0:
        return out
    v = values[:, valid]
    med = np.median(v, axis=1, keepdims=True)
    top = v.max(axis=1, keepdims=True)
    span = np.where(top - med > 1e-9, top - med, 1.0)
    out[:, valid] = (v - med) / span
    return out


def _aggregate(sims: np.ndarray) -> np.ndarray:
    """Combine similarity to several liked movies: mean rewards fitting all of them,
    max rewards a strong match to any one (so mixed tastes aren't averaged into mush)."""
    return 0.5 * sims.mean(axis=0) + 0.5 * sims.max(axis=0)


def franchise_key(title: str) -> str:
    """Rough franchise id from a title: "Toy Story 3" and "Toy Story" share "toy story"."""
    t = str(title).lower().split(":")[0]
    t = re.sub(r"\b(part|chapter|episode|vol\.?|volume)\b.*$", "", t)
    t = re.sub(r"(\s+(\d+|[ivx]+))+\s*$", "", t.strip())
    t = re.sub(r"^(the|a|an)\s+", "", t)
    return re.sub(r"[^\w]+", " ", t).strip()


def franchise_groups(keys, seed_keys=()) -> np.ndarray:
    """Merge keys that extend a shorter one, so "toy story of terror" joins "toy story"."""
    roots = sorted({k for k in list(keys) + list(seed_keys) if len(k) >= 4}, key=len)
    out = []
    for k in keys:
        out.append(next((r for r in roots if k == r or k.startswith(r + " ")), k))
    return np.array(out, dtype=object)


def mmr(relevance: np.ndarray, similarity: np.ndarray, k: int, diversity: float,
        groups=None, max_per_group: int = 2, caps=()) -> list[int]:
    """Maximal marginal relevance: positions of k items balancing relevance and novelty.

    relevance: (m,) scores; similarity: (m, m) pairwise; diversity in [0, 1].
    groups: optional (m,) labels (e.g. franchise) allowed at most max_per_group times.
    caps: more (labels, max) pairs of the same kind. A cap is ignored when nothing
    else is left.
    """
    m = len(relevance)
    k = min(k, m)
    if k <= 0:
        return []
    caps = list(caps) + ([(groups, max_per_group)] if groups is not None else [])
    span = relevance.max() - relevance.min()
    rel = (relevance - relevance.min()) / span if span > 1e-12 else np.ones(m)
    max_sim = np.full(m, -np.inf)
    available = np.ones(m, dtype=bool)
    counts = [dict() for _ in caps]
    chosen: list[int] = []
    while len(chosen) < k:
        novelty = np.clip(max_sim, 0, None) if chosen else np.zeros(m)
        gain = (1 - diversity) * rel - diversity * novelty
        gain[~available] = -np.inf
        for (labels, limit), count in zip(caps, counts):
            full = np.array([count.get(g, 0) >= limit for g in labels])
            if (available & ~full).any():
                gain[full] = -np.inf
        nxt = int(np.argmax(gain))
        chosen.append(nxt)
        available[nxt] = False
        max_sim = np.maximum(max_sim, similarity[nxt])
        for (labels, _), count in zip(caps, counts):
            count[labels[nxt]] = count.get(labels[nxt], 0) + 1
    return chosen


# --------------------------------------------------------------------------- #
# The recommender
# --------------------------------------------------------------------------- #
class HybridRecommender:
    def __init__(self, movies: pd.DataFrame, tfidf, quality: np.ndarray, vectorizer=None,
                 embeddings: DenseSignal | None = None, cf: DenseSignal | None = None,
                 model_name: str | None = None, encoder=None, weights: dict | None = None):
        self.movies = movies.reset_index(drop=True)
        self.tfidf = tfidf.tocsr()
        self.quality = np.asarray(quality, dtype=float)
        self.vectorizer = vectorizer
        self.signals: dict[str, DenseSignal] = {}
        if embeddings is not None:
            self.signals["emb"] = embeddings
        if cf is not None:
            self.signals["cf"] = cf
        self.model_name = model_name
        self._encoder = encoder
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self._label_index = pd.Series(np.arange(len(self.movies)), index=self.movies["Label"])
        self._label_index = self._label_index[~self._label_index.index.duplicated()]
        self._genres = [set(_split(g)) for g in self.movies["Genre"]]
        self._directors = [set(_split(d)) for d in self.movies["Director"]]
        self._stars = [_split(s)[:6] for s in self.movies["Stars"]]
        self._keywords = [_split(k) for k in self.movies["Keywords"].fillna("")]
        votes = np.log1p(self.movies["Votes"].astype(float).fillna(0).to_numpy())
        popularity = votes / votes.max() if votes.max() > 0 else np.zeros(len(votes))
        self.prior = QUALITY_BOOST * self.quality + POPULARITY_BOOST * popularity
        runtime = self.movies.get("Runtime")
        self.short = None
        if runtime is not None:
            runtime = pd.to_numeric(runtime, errors="coerce").to_numpy(dtype=float)
            self.short = np.nan_to_num(runtime, nan=999) < SHORT_FILM_MINUTES
        self._franchise = np.array([franchise_key(t) for t in self.movies["Title"]], dtype=object)

    # ---- construction ---------------------------------------------------- #
    @classmethod
    def load(cls, movies: pd.DataFrame, data_dir: Path | str = DATA_DIR,
             use_faiss: bool | None = None, **kwargs) -> "HybridRecommender":
        """Build from the catalogue plus whatever precomputed files exist in data_dir."""
        movies = movies.reset_index(drop=True)
        data_dir = Path(data_dir)
        vectorizer, tfidf = fit_tfidf(movies)
        emb = cf = None
        model_name = None
        loaded = load_embeddings(movies, data_dir / EMBEDDINGS_PATH.name)
        if loaded is not None:
            vectors, present, model_name = loaded
            if present.any():
                emb = DenseSignal(vectors, present, use_faiss=use_faiss)
        loaded = load_cf(movies, data_dir / CF_PATH.name)
        if loaded is not None and loaded[1].any():
            cf = DenseSignal(*loaded, use_faiss=use_faiss)
        return cls(movies, tfidf, quality_scores(movies), vectorizer=vectorizer,
                   embeddings=emb, cf=cf, model_name=model_name, **kwargs)

    def describe(self) -> dict:
        """Which signals are active and how much of the catalogue they cover."""
        info = {"movies": len(self.movies), "text": 1.0}
        for name, sig in self.signals.items():
            info[name] = round(sig.coverage, 3)
            info[name + "_index"] = sig.index.backend
        if self.model_name:
            info["model"] = self.model_name
        return info

    def indices(self, labels) -> list[int]:
        return [int(self._label_index[l]) for l in labels if l in self._label_index.index]

    # ---- recommendations ------------------------------------------------- #
    def recommend(self, liked_labels, disliked_labels=(), top_n: int = 10, mask=None,
                  diversity: float = 0.3, explain: bool = True) -> pd.DataFrame:
        """Rank movies for someone who liked `liked_labels` (and disliked `disliked_labels`).

        mask: optional boolean array over catalogue rows; only True rows can be returned.
        diversity: 0 = pure relevance, higher = fewer near-duplicates (sequels etc).
        Returns catalogue rows in recommended order with Score (relevance, before the
        diversity rerank), Because_Of (the liked movie it relates to most) and Reason.
        """
        liked = self.indices(liked_labels)
        disliked = [i for i in self.indices(disliked_labels) if i not in liked]
        if not liked or top_n <= 0:
            return self._empty()

        allowed = np.ones(len(self.movies), dtype=bool) if mask is None else np.asarray(mask, bool).copy()
        allowed[liked + disliked] = False
        pool = self._candidate_pool(liked, allowed, top_n)
        if len(pool) == 0:
            return self._empty()

        score, parts = self._score(pool, liked, disliked)
        shortlist = np.argsort(-score, kind="stable")[: max(top_n * 10, 50)]
        if diversity > 0 and len(shortlist) > 1:
            # With several liked movies, no single one may claim more than its share
            # (plus one), so mixed tastes all show up in the list.
            share = -(-top_n // len(liked)) + 1
            caps = [(parts["seed"][shortlist], share)] if len(liked) > 1 else []
            order = mmr(score[shortlist], self._pairwise(pool[shortlist]), top_n, diversity,
                        groups=franchise_groups(self._franchise[pool[shortlist]],
                                                self._franchise[liked]), caps=caps)
            picked = shortlist[order]
        else:
            picked = shortlist[:top_n]

        rows = pool[picked]
        out = self.movies.iloc[rows].assign(Score=score[picked])
        if explain:
            seeds, reasons = zip(*(self._explain(r, liked, {k: v[picked[n]] for k, v in parts.items()})
                                   for n, r in enumerate(rows)))
            out = out.assign(Because_Of=list(seeds), Reason=list(reasons))
        return out

    def _empty(self):
        return self.movies.iloc[0:0].assign(Score=pd.Series(dtype=float),
                                            Because_Of=pd.Series(dtype=object),
                                            Reason=pd.Series(dtype=object))

    def _candidate_pool(self, liked, allowed, top_n) -> np.ndarray:
        """Rows worth scoring: index neighbours of each liked movie, plus top TF-IDF matches.
        Small filtered sets are scored exhaustively so filters never starve the list."""
        n_allowed = int(allowed.sum())
        if n_allowed <= EXACT_LIMIT:
            return np.flatnonzero(allowed)
        k = max(RETRIEVE_PER_SEED, top_n * 20)
        found = set()
        for sig in self.signals.values():
            seeds = [i for i in liked if sig.present[i]]
            if seeds:
                _, ids = sig.index.search(sig.vectors[seeds], k)
                found.update(int(i) for i in ids.ravel() if i >= 0)
        text = np.asarray((self.tfidf[liked] @ self.tfidf.T).max(axis=0).todense()).ravel()
        found.update(np.argpartition(-text, k - 1)[:k].tolist())
        pool = np.array(sorted(found), dtype=int)
        pool = pool[allowed[pool]]
        if len(pool) < top_n * 5:  # filters removed most neighbours: fall back to exhaustive
            pool = np.flatnonzero(allowed)
        return pool

    def _signal_sims(self, rows, seeds) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Per signal: (similarity matrix seeds x rows, rows-have-signal mask)."""
        out = {}
        if seeds:
            text = (self.tfidf[seeds] @ self.tfidf[rows].T).toarray()
            out["text"] = (text, np.ones(len(rows), dtype=bool))
        for name, sig in self.signals.items():
            have = [s for s in seeds if sig.present[s]]
            if have:
                out[name] = (sig.index.similarity(sig.vectors[have], rows), sig.present[rows])
        return out

    def _score(self, pool, liked, disliked):
        liked_sims = self._signal_sims(pool, liked)
        disliked_sims = self._signal_sims(pool, disliked)
        active = {n: self.weights.get(n, 0.0) for n in liked_sims}
        norm = sum(active.values()) or 1.0
        per_seed = np.zeros((len(liked), len(pool)))
        score = np.zeros(len(pool))
        parts = {}
        for name, (sims, present) in liked_sims.items():
            # Scale each liked movie's similarities on its own, so a seed with many
            # close matches (a franchise) can't drown out a seed with few.
            scaled = _scale(sims, present)
            if scaled.shape[0] < len(liked):  # some seeds lack this signal
                have = [i for i, s in enumerate(liked) if self.signals[name].present[s]]
                full = np.zeros((len(liked), len(pool)))
                full[have] = scaled
                scaled = full
            agg = _aggregate(scaled)
            if name in disliked_sims:
                d_sims, d_present = disliked_sims[name]
                agg = agg - DISLIKE_PENALTY * np.clip(_scale(d_sims, d_present), 0, None).max(axis=0)
            w = active[name] / norm
            per_seed += w * scaled
            score += w * agg
            parts[name] = np.where(present, agg, np.nan)
        score += self.prior[pool]
        if self.short is not None and not self.short[liked].any():
            score[self.short[pool]] -= 1.0
        # Remember which liked movie each candidate relates to most, for the explanation.
        parts["seed"] = np.array(liked)[per_seed.argmax(axis=0)]
        return score, parts

    def _pairwise(self, rows) -> np.ndarray:
        if "emb" in self.signals:
            v = self.signals["emb"].vectors[rows]
            sim = v @ v.T
            # Rows without an embedding fall back to TF-IDF similarity.
            missing = ~self.signals["emb"].present[rows]
            if missing.any():
                text = (self.tfidf[rows] @ self.tfidf[rows].T).toarray()
                sim[missing, :] = text[missing, :]
                sim[:, missing] = text[:, missing]
            return sim
        return (self.tfidf[rows] @ self.tfidf[rows].T).toarray()

    # ---- explanations ---------------------------------------------------- #
    def _explain(self, row: int, liked: list[int], parts: dict) -> tuple[str, str]:
        seed = int(parts["seed"])
        seed_title = self.movies.at[seed, "Title"]
        reasons = []
        directors = self._directors[row] & self._directors[seed]
        if directors:
            reasons.append("same director (" + ", ".join(sorted(directors)[:2]) + ")")
        cast = [s for s in self._stars[row] if s in set(self._stars[seed])]
        if cast:
            reasons.append("also stars " + " and ".join(cast[:2]))
        cf = parts.get("cf")
        if cf is not None and not np.isnan(cf) and cf > 0.6:
            reasons.append("popular with people who liked it")
        keywords = [k for k in self._keywords[row]
                    if k in set(self._keywords[seed]) and k.lower() not in TONE_KEYWORDS]
        if keywords:
            reasons.append("themes: " + ", ".join(keywords[:3]))
        emb = parts.get("emb")
        if not keywords and emb is not None and not np.isnan(emb) and emb > 0.6:
            reasons.append("similar story and tone")
        genres = self._genres[row] & self._genres[seed]
        if genres and len(reasons) < 3:
            reasons.append("both " + "/".join(sorted(genres)[:3]))
        if not reasons:
            reasons.append("similar overall")
        return self.movies.at[seed, "Label"], f"Like {seed_title}: " + "; ".join(reasons[:3])

    # ---- free-text search ------------------------------------------------ #
    @property
    def encoder(self):
        """The sentence model, loaded on first use; None if not installed or no embeddings."""
        if self._encoder is None and "emb" in self.signals and self.model_name:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                self._encoder = False
            else:
                self._encoder = SentenceTransformer(self.model_name)
        return self._encoder or None

    def encode_query(self, text: str):
        """Embed free text. Returns ("emb", dense unit vector) when the sentence model is
        available, else ("text", sparse TF-IDF row)."""
        if self.encoder is not None:
            prefix = QUERY_PREFIXES.get(self.model_name, "")
            vec = self.encoder.encode([prefix + text], normalize_embeddings=True)
            return "emb", _normalise(np.asarray(vec))[0]
        if self.vectorizer is None:
            raise RuntimeError("no vectorizer: build with HybridRecommender.load()")
        return "text", self.vectorizer.transform([text])

    def search(self, text: str, top_n: int = 10, mask=None) -> pd.DataFrame:
        """Movies matching a description like "slow-burn sci-fi like Arrival"."""
        n = len(self.movies)
        allowed = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, bool)
        total = np.zeros(n)
        weight = 0.0
        if self.vectorizer is not None:
            text_sim = np.asarray((self.vectorizer.transform([text]) @ self.tfidf.T).todense()).ravel()
            w = SEARCH_TEXT_WEIGHT if self.encoder is not None else 1.0
            total += w * _scale(text_sim, allowed)[0]
            weight += w
        if self.encoder is not None:
            _, vec = self.encode_query(text)
            sig = self.signals["emb"]
            emb_sim = sig.index.similarity(vec)[0]
            total += (1 - SEARCH_TEXT_WEIGHT) * _scale(emb_sim, allowed & sig.present)[0]
            weight += 1 - SEARCH_TEXT_WEIGHT
        if weight == 0:
            return self._empty().drop(columns=["Because_Of", "Reason"])
        score = total / weight + self.prior
        score[~allowed] = -np.inf
        top_n = min(top_n, int(allowed.sum()))
        if top_n <= 0:
            return self._empty().drop(columns=["Because_Of", "Reason"])
        top = np.argpartition(-score, top_n - 1)[:top_n]
        top = top[np.argsort(-score[top], kind="stable")]
        return self.movies.iloc[top].assign(Score=score[top])


def save_npz(path: Path, **arrays) -> None:
    """Write atomically, so a crashed build never leaves a half-written file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def write_meta(path: Path, **meta) -> None:
    Path(path).with_suffix(".json").write_text(json.dumps(meta, indent=2))
