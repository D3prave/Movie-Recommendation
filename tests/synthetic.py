"""A fake TMDB catalogue in the build script's own output format, for tests and load checks."""

import random

GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama",
          "Family", "Fantasy", "History", "Horror", "Music", "Mystery", "Romance",
          "Science Fiction", "Thriller", "War", "Western"]
WORDS = ("love war space heist detective family robot ghost city island king queen river "
         "storm secret journey revenge dream prison school band desert ocean train night "
         "village empire virus alien dragon wizard spy lawyer doctor soldier farmer").split()


def fake_details(n, seed=0):
    rng = random.Random(seed)
    people = [f"Person {i}" for i in range(max(50, n // 4))]
    out = []
    for i in range(n):
        year = rng.randint(1925, 2026)
        out.append({
            "id": i + 1,
            "imdb_id": f"tt{i:07d}",
            "title": " ".join(rng.choice(WORDS).title() for _ in range(rng.randint(1, 3))),
            "release_date": f"{year}-{rng.randint(1, 12):02d}-01",
            "genres": rng.sample(GENRES, rng.randint(1, 3)),
            "overview": " ".join(rng.choice(WORDS) for _ in range(30)),
            "tagline": "",
            "directors": [rng.choice(people)],
            "cast": rng.sample(people, 6),
            "keywords": rng.sample(WORDS, 5),
            "runtime": rng.randint(70, 180),
            "original_language": "en",
            "vote_average": round(rng.uniform(3, 9), 1),
            "vote_count": int(rng.paretovariate(1.2) * 100),
            "popularity": rng.uniform(1, 100),
            "poster_path": f"/p{i}.jpg",
            "adult": False,
        })
    return out
