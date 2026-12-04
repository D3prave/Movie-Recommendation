# **🎥 Movie Recommendation System**

A web application that recommends movies based on your preferences and movie similarity (genre, title, overview, main stars etc.)  
Built with Python and Streamlit.

## **🚀 Features**

Personalized Recommendations: Select movies you've liked, and the app suggests similar movies.  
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

imdb_top_1000.csv: The movie catalogue (IMDb top 1000).  

## **🧠 How recommendations work**

recommender.py builds TF-IDF features from each movie's genres, overview, director and top four stars when the app starts.  
For the movies you pick, it averages their content similarity to every other movie and lifts the score by up to 15% for higher IMDb ratings.  
Similarity is computed only for your picks, so no precomputed matrix is stored.  

## **🧪 Tests**

- pip install -r requirements-dev.txt
- pytest

## **📖 Usage**

1. Recommendations Tab  
- Select/Type in movies you've liked from the dropdown.  
- Click Get Recommendations to see similar movies with their details and posters.
2. Top Movies Tab  
- Browse top-rated movies by genre.  
- Sort movies by IMDb ratings or meta scores.  
- Adjust the number of movies displayed (10, 50, or 100).

## **🚀 Live Demo**

Check out the working app here: [Movie Recommendation System](https://movie-recommendation-deprave.streamlit.app)

## **🌐 TMDB API Integration**

Posters are fetched using the TMDB API. Ensure you have a valid TMDB API key in the .env file.

## **🛡️ License**

This project is licensed under the MIT License.
