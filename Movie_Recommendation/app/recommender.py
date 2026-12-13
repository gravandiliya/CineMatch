
import pandas as pd
import requests

from pathlib import Path
from functools import lru_cache

from config import (
    TMDB_API_KEY,
    TMDB_BASE_URL,
    TMDB_IMAGE_BASE_URL
)

BASE_DIR = Path(__file__).resolve().parent.parent

MOVIES_PATH = BASE_DIR / "data" / "movies_clean.csv"
RATINGS_PATH = BASE_DIR / "data" / "ratings_clean.csv"


def load_movies():
    return pd.read_csv(MOVIES_PATH)


def load_ratings():
    return pd.read_csv(RATINGS_PATH)


@lru_cache(maxsize=500)
def get_movie_poster(title):

    url = f"{TMDB_BASE_URL}/search/movie"

    params = {
        "api_key": TMDB_API_KEY,
        "query": title
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()

        results = response.json().get("results", [])

        if results:
            poster_path = results[0].get("poster_path")

            if poster_path:
                return f"{TMDB_IMAGE_BASE_URL}{poster_path}"

    except requests.RequestException:
        return None

    return None


def search_movies(query):

    movies = load_movies()

    if not query.strip():
        return movies.head(0)

    results = movies[
        movies["title"].str.contains(
            query,
            case=False,
            na=False,
            regex=False
        )
    ].copy()

    results = results.head(20)

    results["poster_url"] = results["title"].apply(
        get_movie_poster
    )

    return results


def recommend_movies(movie_id, top_n=12):

    movies = load_movies()
    ratings = load_ratings()

    selected = movies[movies["movieId"] == movie_id]

    if selected.empty:
        return pd.DataFrame()

    selected_genres = set(
        selected.iloc[0]["genres"].split("|")
    )

    movie_stats = ratings.groupby("movieId").agg(
        average_rating=("rating", "mean"),
        rating_count=("rating", "count")
    ).reset_index()

    results = movies.merge(
        movie_stats,
        on="movieId",
        how="left"
    )

    results["average_rating"] = results["average_rating"].fillna(0)
    results["rating_count"] = results["rating_count"].fillna(0)

    results = results[
        results["movieId"] != movie_id
    ].copy()

    def genre_similarity(genres):

        genres = set(str(genres).split("|"))

        if not selected_genres:
            return 0

        return len(selected_genres & genres) / len(selected_genres)

    results["genre_score"] = results["genres"].apply(
        genre_similarity
    )

    global_average = ratings["rating"].mean()
    minimum_votes = 20

    results["weighted_rating"] = (
        (results["rating_count"] / (results["rating_count"] + minimum_votes))
        * results["average_rating"]
        +
        (minimum_votes / (results["rating_count"] + minimum_votes))
        * global_average
    )

    results = results[
        results["genre_score"] > 0
    ].copy()

    results["poster_url"] = results["title"].apply(
        get_movie_poster
    )

    results = results.sort_values(
        by=["genre_score", "weighted_rating"],
        ascending=False
    )

    return results.head(top_n)
