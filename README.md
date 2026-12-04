# **🎥 Movie Recommendation System**

A Streamlit app that recommends movies from a catalogue of about 24,000 films (every movie on TMDB with at least 100 votes), refreshed daily.

**Live app:** [movie-recommendation-deprave.streamlit.app](https://movie-recommendation-deprave.streamlit.app)

## **🚀 What it does**

- **Recommendations**: pick one or more movies you liked, and optionally some you didn't, to steer away from similar films. Each result comes with a one-line reason, such as "Like Arrival: same director (Denis Villeneuve); themes: alien contact".
- **Filters**: release year, genres, runtime, original language, minimum votes, and "only what I can stream" on your own services.
- **Search in plain words**: "slow-burn sci-fi like Arrival", "feel-good 90s comedy", "korean thriller after 2010". The app shows how it read the query: seed movies, genres, decades, length, language and mood.
- **Where to watch**: where each movie streams, rents or sells in your country (JustWatch data via TMDB).
- **Ratings and watchlist**: rate any movie 1 to 5 stars and save films for later. The For you tab recommends from your ratings: 4 and 5 stars pull towards similar films, 1 and 2 stars push away. On the public app each visitor's ratings stay in their own browser (localStorage), private to them; on your own computer they're saved in data/user_profile.json (set PROFILE_STORAGE=file or browser to override). Export and import are on the My movies tab.
- **Top movies**: browse by genre, sorted by vote-weighted rating, votes or year.

## **🧠 How recommendations work**

No language model and nothing to download: the recommender is built from the catalogue in a couple of seconds when the app starts (engine.py, HybridRecommender).

Every candidate is scored against the movies you picked with these signals:

- **Exact overlaps (45%)**: TF-IDF over genres, keywords, plot, director and top cast. Catches the same director, the same actors and shared keywords.
- **Themes (25%)**: the same TF-IDF compressed into 150 latent topics (LSA), so films about similar things match without sharing exact words.
- **People who liked X also liked Y (30%)**: item factors learned from MovieLens ratings. Only used when data/cf.npz exists, which is only in a local clone that built it (see below). The online app uses the first two signals.

Each signal is scaled per liked movie so its median candidate scores 0 and its best match 1, which stops one rare keyword from dominating. Small boosts go to better-rated and more-voted films, so obscure near-duplicates don't crowd out the films people know. Short films only appear when you picked one. With several picks, a movie gets credit both for fitting all of them and for strongly matching any one, and no single pick can take more than its share of the list. Movies you mark as disliked push similar films down.

Candidates come from a vector index (NumPy, or FAISS if installed). The top of the list is then reranked for variety (maximal marginal relevance, at most two films per franchise).

Ratings are weighted by vote count (IMDb's Bayesian formula), so a 9.5 from 120 votes doesn't beat an 8.6 from two million.

## **☁️ How the online app gets its data**

The catalogue isn't stored in git. Instead:

1. **Every night at 03:30 UTC**, the GitHub Action "Refresh data" (.github/workflows/refresh-data.yml) builds the catalogue from the TMDB API. The first run is a full build (about 20 to 30 minutes). Later runs are incremental: they add new releases, re-fetch edited movies and refresh the 1,000 oldest entries, so every movie is updated within a month.
2. It **encrypts** the result and uploads it to the repo's [data release](https://github.com/D3prave/Movie-Recommendation/releases/tag/data). It's encrypted because the repo is public and the data belongs to TMDB, so it shouldn't be handed out as a dataset.
3. **The app downloads and decrypts it** at startup and checks again every 6 hours (data_sync.py), so it picks up each refresh without a restart. If a download fails it keeps the data it has, and with no data at all it falls back to the original imdb_top_1000.csv.

You can start a build any time from Actions > Refresh data > Run workflow. Tick "full build" to start over from scratch.

**Secrets** (already set up; listed here in case they need changing):

| Where | Name | Value |
|---|---|---|
| GitHub: Settings > Secrets and variables > Actions | TMDB_API_KEY | your TMDB v3 key or v4 read token |
| GitHub: same page | DATA_KEY | a long random passphrase (openssl rand -base64 32) |
| Streamlit Cloud: app Settings > Secrets | DATA_KEY | the same passphrase |
| Streamlit Cloud: app Settings > Secrets | TMDB_API_KEY | your TMDB key (for where-to-watch) |

Changing DATA_KEY means changing it in both places and re-running the workflow.

## **🛠️ Running it locally**

- git clone https://github.com/D3prave/Movie-Recommendation.git
- cd Movie-Recommendation
- python -m venv .venv && source .venv/bin/activate (Python 3.11 to 3.13)
- pip install -r requirements.txt
- Create a .env file from .env.example with your TMDB_API_KEY. Optionally set TMDB_REGION (for example PL) for where-to-watch.
- streamlit run streamlit_app.py

To get the catalogue, either:
- **download the published one**: add DATA_KEY to .env and run python data_sync.py pull, or
- **build your own**: python scripts/build_catalogue.py (about 19 minutes on a MacBook; --min-votes 500 for a smaller set, --max-movies 2000 for a quick test). The build is resumable: raw responses are cached in data/cache/.

Without DATA_KEY in .env the app never downloads anything and uses your local data/movies.parquet.

### **Optional: MovieLens "people also liked" signal**

- python scripts/build_cf.py downloads MovieLens 32M (about 240 MB, 1.1 GB unpacked) to data/movielens/ and writes data/cf.npz (about 3 MB) in a few minutes. data/movielens/ can be deleted afterwards.

MovieLens data is for non-commercial use and may not be redistributed, so it stays on your machine: it isn't committed or published, and the online app doesn't use it. F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4.

### **Optional: refresh a local catalogue on a Mac**

The online app doesn't need this. It's only for keeping your own local build fresh.

- python scripts/build_catalogue.py --refresh updates an existing build in a few minutes.

To run it daily at 04:30 with launchd, which catches up after the Mac wakes:
1. cp scripts/com.movierecommendation.refresh.plist ~/Library/LaunchAgents/
2. In the copy, replace REPO_PATH with the full path of your clone.
3. launchctl load ~/Library/LaunchAgents/com.movierecommendation.refresh.plist

It runs scripts/refresh_catalogue.sh, which uses the repo's .venv and logs to data/refresh.log. Test it with launchctl start com.movierecommendation.refresh, and turn it off with launchctl unload on the same path. On Linux, use cron: 30 4 * * * /path/to/Movie-Recommendation/scripts/refresh_catalogue.sh

## **🗂️ Files**

| File | What it is |
|---|---|
| streamlit_app.py | The app |
| engine.py | The hybrid recommender |
| recommender.py | Loads either catalogue into the same columns; Top movies sorting |
| features.py | Filters, ratings and watchlist (browser or file storage) |
| nl_search.py | Reads plain-word searches (rule-based, no AI) |
| watch_providers.py | Where-to-watch lookups via TMDB |
| data_sync.py | Downloads and decrypts the published data |
| scripts/build_catalogue.py | Builds or refreshes data/movies.parquet from TMDB |
| scripts/build_cf.py | Builds data/cf.npz from MovieLens |
| imdb_top_1000.csv | The original 1,000-movie dataset, used as a fallback |
| movie_recommendation.ipynb | The original exploration notebook |

## **🧪 Tests**

- pip install -r requirements.txt pytest ruff
- pytest
- ruff check .

The tests use synthetic data and fake API clients, so they need no keys or network. GitHub Actions runs ruff and pytest (Python 3.11 and 3.13) on every pull request and on pushes to main.

## **🌐 Data credits**

Movie data and posters come from [TMDB](https://www.themoviedb.org). This product uses the TMDB API but is not endorsed or certified by TMDB. Where-to-watch data is supplied by JustWatch, credited in the app.

## **🛡️ License**

This project is licensed under the MIT License.
