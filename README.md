# **🎥 Movie Recommendation System**

A web application that recommends movies based on your preferences and movie similarity (genre, title, overview, main stars etc.)  
Built with Python and Streamlit.

## **🚀 Features**

Recommendations from several movies: pick as many as you liked, and optionally some you didn't, to steer away from similar films.  
Filters: release year, genres, runtime, original language, minimum votes, and "only what I can stream" on your own services.  
Where to watch: each movie shows where it streams, rents or sells in your country (JustWatch data via TMDB).  
Ratings and watchlist: rate any movie 1-5 stars and save films for later. The For you tab recommends from your ratings (4-5 stars pull towards similar films, 1-2 stars push away). Saved locally in data/user_profile.json, with export and import.  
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

data/movies.parquet: The full catalogue, built from TMDB (about 24k movies at 100+ votes). Git-ignored: build it locally. Used when present.  
imdb_top_1000.csv: The original IMDb top 1000. Used as a fallback when data/movies.parquet hasn't been built.  

## **📦 Building the big catalogue**

The catalogue is built from the TMDB API with your own key (the same one used for posters):  
- python scripts/build_catalogue.py  
  (every movie with at least 100 TMDB votes, about 24k films; took about 19 minutes on a MacBook)
- python scripts/build_catalogue.py --min-votes 500 for a smaller, better-known set
- python scripts/build_catalogue.py --max-movies 2000 for a quick test build

The build is resumable: raw responses are cached in data/cache/ (git-ignored), so rerunning after an interruption continues where it stopped. Delete data/cache/ to refresh ratings and new releases.  
With the TMDB catalogue, posters come straight from the data, so the key is only needed at run time for where-to-watch lookups.

TMDB data is free for non-commercial use with attribution, which the app shows in its footer. This product uses the TMDB API but is not endorsed or certified by TMDB.

## **🧠 How recommendations work**

engine.py's HybridRecommender scores every candidate against the movies you picked with up to three signals, each turned into a z-score and mixed by weight:

- Meaning (45%): sentence embeddings of each movie's title, genres, director, top cast, keywords and plot, so "a linguist talks to aliens" matches films about first contact even with no shared words. Precomputed into data/embeddings.npz.
- Exact overlaps (30%): the TF-IDF model from recommender.py, which catches the same director, the same actors and shared keywords. Always on.
- People who liked X also liked Y (25%): item factors learned from MovieLens ratings. Precomputed into data/cf.npz.

Signals that haven't been built are simply skipped, so with neither file the app runs on TF-IDF alone, as before. A small boost goes to better-rated films (weighted by vote count). With several picks, a movie gets credit both for fitting all of them and for strongly matching any one, so mixed tastes aren't averaged into mush. Movies you mark as disliked push similar films down.

Candidates come from a vector index (FAISS when installed, NumPy otherwise; exact search up to 250k movies, HNSW above), then the top of the list is reranked for variety (maximal marginal relevance, at most two films per franchise), and each pick gets a one-line reason such as "Like Arrival: same director (Denis Villeneuve); themes: alien contact".

## **⚡ Building embeddings and ratings factors (optional)**

Both are built once on your machine after the catalogue, and git-ignored:

- pip install -r requirements-ml.txt (sentence-transformers and faiss-cpu)
- python scripts/build_embeddings.py: downloads a small model (~90 MB) from Hugging Face on first run, then encodes every movie (a few minutes on a laptop CPU). Reruns only re-encode movies whose text changed. Use --model to try another sentence-transformers model and --device mps on Apple Silicon.
- python scripts/build_cf.py: downloads MovieLens 32M (~240 MB) to data/movielens/ and factorises it (a few minutes). --dataset ml-latest-small is a quick 100k-rating test.

The app itself only needs requirements.txt to use these files; sentence-transformers is only loaded for free-text search.

MovieLens data is provided by GroupLens for non-commercial use and may not be redistributed, which is why neither the download nor the derived data/cf.npz is committed. F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4.

## **🧪 Tests**

- pip install -r requirements-dev.txt
- pytest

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
