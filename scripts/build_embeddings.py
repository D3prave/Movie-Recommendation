"""Precompute sentence embeddings for every movie in the catalogue.

Usage:
    pip install -r requirements-ml.txt
    python scripts/build_embeddings.py                  # after build_catalogue.py
    python scripts/build_embeddings.py --model BAAI/bge-small-en-v1.5

Each movie is embedded from its title, genres, director, top cast, keywords and
plot. Output: data/embeddings.npz (git-ignored), which engine.HybridRecommender
loads automatically. Re-running only re-encodes movies whose text changed, so a
refresh after a catalogue rebuild takes seconds rather than minutes.

The first run downloads the model (~90 MB for the default) from Hugging Face.
On a recent Mac, ~24k movies take a few minutes on CPU.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import DEFAULT_MODEL, DOC_PREFIXES, EMBEDDINGS_PATH, embedding_texts, movie_keys, save_npz, text_hash  # noqa: E402
from recommender import load_movies  # noqa: E402


def load_previous(path: Path, model: str) -> dict[str, tuple[str, np.ndarray]]:
    """key -> (text hash, vector) from an earlier run with the same model."""
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        if str(data["model"]) != model or "hashes" not in data:
            return {}
        return {k: (h, v) for k, h, v in zip(data["keys"], data["hashes"], data["vectors"])}


def default_encoder(model_name: str, batch_size: int, device: str | None):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("sentence-transformers is not installed: pip install -r requirements-ml.txt")
    model = SentenceTransformer(model_name, device=device)

    prefix = DOC_PREFIXES.get(model_name, "")

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode([prefix + t for t in texts], batch_size=batch_size, normalize_embeddings=True,
                            show_progress_bar=True, convert_to_numpy=True)

    return encode


def build(movies, encode, model_name: str, previous: dict) -> dict[str, np.ndarray]:
    keys = movie_keys(movies)
    texts = embedding_texts(movies)
    hashes = np.array([text_hash(t) for t in texts])
    todo = [i for i, (k, h) in enumerate(zip(keys, hashes))
            if k not in previous or previous[k][0] != h]
    print(f"Embeddings: {len(keys) - len(todo)} unchanged, {len(todo)} to encode")
    fresh = encode([texts[i] for i in todo]) if todo else np.empty((0, 0), np.float32)
    dim = fresh.shape[1] if len(todo) else len(next(iter(previous.values()))[1])
    vectors = np.zeros((len(keys), dim), dtype=np.float32)
    for n, i in enumerate(todo):
        vectors[i] = fresh[n]
    reused = np.setdiff1d(np.arange(len(keys)), todo)
    for i in reused:
        vectors[i] = previous[keys[i]][1]
    return {
        "keys": keys.astype(str),
        "hashes": hashes.astype(str),
        # float16 halves the file; cosine rankings are unaffected at this precision.
        "vectors": vectors.astype(np.float16),
        "model": np.array(model_name),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"sentence-transformers model (default {DEFAULT_MODEL})")
    p.add_argument("--catalogue", type=Path, default=None, help="catalogue file (default: what the app loads)")
    p.add_argument("--out", type=Path, default=EMBEDDINGS_PATH)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None, help="cpu, mps or cuda (default: auto)")
    p.add_argument("--full", action="store_true", help="re-encode everything, ignoring the previous file")
    args = p.parse_args(argv)

    movies = load_movies(args.catalogue)
    print(f"Loaded {len(movies)} movies")
    previous = {} if args.full else load_previous(args.out, args.model)
    started = time.time()
    arrays = build(movies, default_encoder(args.model, args.batch_size, args.device), args.model, previous)
    save_npz(args.out, **arrays)
    size_mb = args.out.stat().st_size / 1e6
    print(f"Wrote {len(arrays['keys'])} embeddings to {args.out} ({size_mb:.1f} MB) "
          f"in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
