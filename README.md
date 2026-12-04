# **🎥 Movie Recommendation System**

A web application that recommends movies based on your preferences and movie similarity (genre, title, overview, main stars etc.)  
Built with Python and Streamlit.

## **🚀 Features**

Recommendations from several movies: pick as many as you liked, and optionally some you didn't, to steer away from similar films.  
Filters: release year, genres, runtime, original language, minimum votes, and "only what I can stream" on your own services.  
Where to watch: each movie shows where it streams, rents or sells in your country (JustWatch data via TMDB).  
Ratings and watchlist: rate any movie 1-5 stars and save films for later. The For you tab recommends from your ratings (4-5 stars pull towards similar films, 1-2 stars push away). On your own computer they're saved in data/user_profile.json; on the public app each visitor's profile stays in their own browser (localStorage), private to them. Set PROFILE_STORAGE=file or browser to override. Export and import work in both.  
Natural-language search: type things like "slow-burn sci-fi like Arrival", "feel-good 90s comedy" or "korean thriller after 2010".  
Top Movies Browsing: Explore top-rated movies by genre, IMDb ratings, or meta scores.  
Rich Information: View movie details, including genres, IMDb ratings, meta scores, and overviews.  
Visual Appeal: Displays movie posters fetched from TMDB.

## **📋 Prerequisites**

Python: Version 3.7 or higher  
TMDB API Key: Obtain an API key from [TMDB](https://developer.themoviedb.org/docs/getting-started)

## **🛠️ Setup Instructions**

Clone the Repository:
- git clone https://github.com/D3prave/Movie-Recommendation.git
- cd Movie-Recommendation

Install Dependencies: Install the required Python libraries:
- pip install -r requirements.txt

Set Up TMDB API Key:  
- Create a .env file in the Movie-Recommendation directory
- Add your TMDB API key to the .env file: (see .env.example)
- Without a key, the app falls back to the smaller posters included in the dataset.

Run the Application: Launch the Streamlit app with:
- streamlit run streamlit_app.py

## **🗂️ Data Files**

data/movies.parquet: The full catalogue, built from TMDB (about 24k movies at 100+ votes). Git-ignored: build it locally, or let the app download the published copy (see Deploying below). Used when present.  
imdb_top_1000.csv: The original IMDb top 1000. Used as a fallback when data/movies.parquet hasn't been built.  

## **📦 Building the big catalogue**

The catalogue is built from the TMDB API with your own key (the same one used for posters):  
- python scripts/build_catalogue.py  
  (every movie with at least 100 TMDB votes, about 24k films; took about 19 minutes on a MacBook)
- python scripts/build_catalogue.py --min-votes 500 for a smaller, better-known set
- python scripts/build_catalogue.py --max-movies 2000 for a quick test build

The build is resumable: raw responses are cached in data/cache/ (git-ignored), so rerunning after an interruption continues where it stopped.  

## **🔄 Keeping the catalogue fresh**

- python scripts/build_catalogue.py --refresh

This updates an existing build in a few minutes instead of rebuilding from scratch. It re-runs discovery (about 1,300 quick requests) so new releases and films that crossed the vote threshold join and deleted ones drop out, re-fetches movies TMDB reports as edited since the last refresh, and re-fetches the 1,000 movies whose cached details are oldest so ratings and vote counts keep moving. Run daily, every movie is re-fetched in under a month. Use --stale-batch to change the 1,000. The catalogue file is replaced in one step, so the app never reads a half-written file, but a running app keeps the data it loaded until it's restarted.

To run it automatically on a Mac (launchd runs a missed job when the Mac wakes up, which cron doesn't):
1. cp scripts/com.movierecommendation.refresh.plist ~/Library/LaunchAgents/
2. In the copy, replace REPO_PATH with the full path of your clone (for example /Users/you/Documents/Movie-Recommendation).
3. launchctl load ~/Library/LaunchAgents/com.movierecommendation.refresh.plist

It runs daily at 04:30 through scripts/refresh_catalogue.sh, which uses the repo's .venv when there is one and appends to data/refresh.log. Test it right away with launchctl start com.movierecommendation.refresh, and turn it off with launchctl unload on the same path.  
On Linux, use cron instead: 30 4 * * * /path/to/Movie-Recommendation/scripts/refresh_catalogue.sh

With the TMDB catalogue, posters come straight from the data, so the key is only needed at run time for where-to-watch lookups.

TMDB data is free for non-commercial use with attribution, which the app shows in its footer. This product uses the TMDB API but is not endorsed or certified by TMDB.

## **☁️ Deploying (Streamlit Cloud)**

The data files aren't in git, so the deployed app downloads them. A scheduled GitHub Action (.github/workflows/refresh-data.yml) builds the catalogue from TMDB every day at 03:30 UTC (a full build the first time, then --refresh), encrypts it and uploads it to the repo's "data" release. The app (data_sync.py) downloads and decrypts it at startup and checks again every 6 hours, so it picks up each refresh without a restart. The files are encrypted because the repo is public and the data belongs to TMDB, so it shouldn't be handed out as a dataset.

One-time setup:
1. Make a passphrase: openssl rand -base64 32
2. In GitHub, under Settings > Secrets and variables > Actions, add two repository secrets: TMDB_API_KEY (your TMDB key) and DATA_KEY (the passphrase).
3. In Streamlit Cloud, open the app's Settings > Secrets and add: DATA_KEY = "the same passphrase"
4. In GitHub, under Actions > Refresh data, click Run workflow once instead of waiting for the night.

MovieLens collaborative filtering (data/cf.npz) is not published, because MovieLens data may not be redistributed: the online app recommends on content alone, and cf.npz only works in a local clone that built it.

Without DATA_KEY nothing is downloaded, so a local clone keeps using its own data/movies.parquet. To pull the published files locally instead, set DATA_KEY in .env and run python data_sync.py pull.

## **🧠 How recommendations work**

engine.py's HybridRecommender scores every candidate against the movies you picked with up to three signals, mixed by weight:

- Exact overlaps (45%): TF-IDF over genres, keywords, plot, director and top cast, which catches the same director, the same actors and shared keywords.
- Themes (25%): the same TF-IDF compressed into 150 latent topics (LSA), so films about similar things match without sharing exact words. Computed in a couple of seconds at startup; no model or download.
- People who liked X also liked Y (30%): item factors learned from MovieLens ratings, loaded from data/cf.npz when it exists.

Each signal is scaled per liked movie so its median candidate scores 0 and its best match 1, which keeps one rare keyword from dominating. Small boosts go to better-rated and more-voted films, so obscure near-duplicates don't crowd out the films people know, and short films only appear when you picked one. With several picks, a movie gets credit both for fitting all of them and for strongly matching any one, and no single pick may claim more than its share of the list. Movies you mark as disliked push similar films down.

Candidates come from a vector index (NumPy, or FAISS if you pip install faiss-cpu), then the top of the list is reranked for variety (maximal marginal relevance, at most two films per franchise), and each pick gets a one-line reason such as "Like Arrival: same director (Denis Villeneuve); themes: alien contact".

## **⚡ Building the ratings factors (optional)**

- python scripts/build_cf.py: downloads MovieLens 32M (~240 MB, 1.1 GB unpacked) to data/movielens/ and factorises it in a few minutes, writing data/cf.npz (~3 MB). --dataset ml-latest-small is a quick 100k-rating test. data/movielens/ can be deleted afterwards.

MovieLens data is provided by GroupLens for non-commercial use and may not be redistributed, which is why neither the download nor data/cf.npz is committed. F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4.

## **🧪 Tests**

- pip install -r requirements.txt pytest ruff
- pytest
- ruff check .

The tests use a synthetic catalogue and a fake TMDB client, so they need no API key or network. GitHub Actions runs ruff and pytest (Python 3.11 and 3.13) on every pull request and on pushes to main.

## **📖 Usage**

1. Recommendations Tab  
- Select/Type in one or more movies you've liked; optionally add some to steer away from.  
- Open Filters to narrow by year, genre, runtime, language or your streaming services.  
- Click Get Recommendations to see similar movies with their details and posters.
2. Search Tab  
- Describe what you want in plain words. The app shows how it read your query: seed movies ("like Heat"), genres, decades ("90s", "after 2010"), length ("short", "under 2 hours"), language ("korean", "foreign") and moods ("slow-burn", "feel-good", "mind-bending").  
3. For you Tab  
- Personal picks from the stars you've given. Rate movies on any card first.
4. My movies Tab  
- Your watchlist and ratings, plus profile backup and import.
5. Sidebar  
- Choose your country and streaming services (needs TMDB_API_KEY and the TMDB catalogue). Set TMDB_REGION in .env to change the default country.
6. Top Movies Tab  
- Browse top-rated movies by genre.  
- Sort movies by IMDb ratings or meta scores.  
- Adjust the number of movies displayed (10, 50, or 100).

## **🚀 Live Demo**

Check out the working app here: [Movie Recommendation System](https://movie-recommendation-deprave.streamlit.app)

## **🌐 TMDB API Integration**

Posters are fetched using the TMDB API. Ensure you have a valid TMDB API key in the .env file.  
Where-to-watch data also comes from the TMDB API (it is supplied by JustWatch, which the app credits next to it). Lookups happen live and are cached for a day.

## **🛡️ License**

This project is licensed under the MIT License.
