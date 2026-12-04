"""Learn "people who liked X also liked Y" item factors from MovieLens ratings.

Usage:
    python scripts/build_cf.py                     # MovieLens 32M (~240 MB download)
    python scripts/build_cf.py --dataset ml-latest-small   # 100k ratings, quick test

Downloads the dataset to data/movielens/ (once), then factorises the
item x user rating matrix with truncated SVD. Ratings are centred on each
user's mean, so a 2-star rating pushes films apart rather than together.

Output: data/cf.npz (git-ignored) with one unit vector per movie, keyed by
TMDB id via MovieLens's links.csv. engine.HybridRecommender loads it
automatically.

Licence: the MovieLens datasets are provided by GroupLens for non-commercial
use and may not be redistributed. Both the download and the derived factors
stay on this machine and out of git. See
https://files.grouplens.org/datasets/movielens/ml-32m-README.html
F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
History and Context. ACM TiiS 5, 4: 19:1-19:19.
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import CF_PATH, save_npz  # noqa: E402

BASE_URL = "https://files.grouplens.org/datasets/movielens/"
DATASETS = ("ml-32m", "ml-latest-small", "ml-latest", "ml-25m")


def download(dataset: str, dest: Path) -> Path:
    """Fetch and unzip a MovieLens dataset unless it is already there."""
    folder = dest / dataset
    if (folder / "ratings.csv").exists():
        return folder
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / f"{dataset}.zip"
    if not archive.exists():
        url = f"{BASE_URL}{dataset}.zip"
        print(f"Downloading {url}")
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            tmp = archive.with_suffix(".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
            tmp.replace(archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(dest)
    return folder


def read_ratings(folder: Path) -> pd.DataFrame:
    return pd.read_csv(folder / "ratings.csv", usecols=["userId", "movieId", "rating"],
                       dtype={"userId": "int32", "movieId": "int32", "rating": "float32"})


def read_links(folder: Path) -> pd.Series:
    links = pd.read_csv(folder / "links.csv", usecols=["movieId", "tmdbId"]).dropna()
    return links.set_index("movieId")["tmdbId"].astype("int64")


def item_factors(ratings: pd.DataFrame, links: pd.Series, dims: int = 64,
                 min_item_ratings: int = 20, min_user_ratings: int = 5, seed: int = 0):
    """Return (tmdb_ids, unit factors, rating counts) for movies with enough ratings."""
    ratings = ratings[ratings["movieId"].isin(links.index)]
    item_counts = ratings["movieId"].value_counts()
    ratings = ratings[ratings["movieId"].isin(item_counts.index[item_counts >= min_item_ratings])]
    user_counts = ratings["userId"].value_counts()
    ratings = ratings[ratings["userId"].isin(user_counts.index[user_counts >= min_user_ratings])]
    if ratings.empty:
        raise ValueError("no ratings left after filtering; lower --min-ratings")

    items, item_idx = np.unique(ratings["movieId"].to_numpy(), return_inverse=True)
    _, user_idx = np.unique(ratings["userId"].to_numpy(), return_inverse=True)
    values = ratings["rating"].to_numpy(dtype=np.float32)
    user_mean = np.bincount(user_idx, weights=values) / np.bincount(user_idx)
    centred = (values - user_mean[user_idx]).astype(np.float32)
    # A rating exactly at the user's mean would vanish from the sparse matrix; keep a trace.
    centred[centred == 0] = 1e-3

    matrix = sparse.csr_matrix((centred, (item_idx, user_idx)),
                               shape=(len(items), user_idx.max() + 1))
    dims = max(1, min(dims, min(matrix.shape) - 1))
    svd = TruncatedSVD(n_components=dims, n_iter=7, random_state=seed)
    factors = svd.fit_transform(matrix).astype(np.float32)
    norms = np.linalg.norm(factors, axis=1, keepdims=True)
    factors = np.divide(factors, norms, out=np.zeros_like(factors), where=norms > 0)
    counts = np.bincount(item_idx, minlength=len(items)).astype(np.int32)
    tmdb_ids = links.reindex(items).to_numpy(dtype=np.int64)
    # Several MovieLens ids can map to one TMDB id; keep the most-rated.
    order = np.argsort(-counts, kind="stable")
    _, first = np.unique(tmdb_ids[order], return_index=True)
    keep = np.sort(order[first])
    return tmdb_ids[keep], factors[keep], counts[keep]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="ml-32m", choices=DATASETS)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "movielens")
    p.add_argument("--dims", type=int, default=64, help="latent dimensions (default 64)")
    p.add_argument("--min-ratings", type=int, default=20,
                   help="ignore movies with fewer ratings than this (default 20)")
    p.add_argument("--out", type=Path, default=CF_PATH)
    args = p.parse_args(argv)

    started = time.time()
    folder = download(args.dataset, args.data_dir)
    ratings = read_ratings(folder)
    print(f"Read {len(ratings):,} ratings")
    tmdb_ids, factors, counts = item_factors(ratings, read_links(folder), args.dims, args.min_ratings)
    save_npz(args.out, tmdb_ids=tmdb_ids, factors=factors.astype(np.float16), counts=counts,
             dataset=np.array(args.dataset))
    print(f"Wrote factors for {len(tmdb_ids):,} movies to {args.out} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
