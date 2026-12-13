
import streamlit as st
import pandas as pd

from recommender import load_movies, load_ratings

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------
# LOAD CSS
# --------------------------------

with open("app/style.css", "r", encoding="utf-8") as file:
    st.markdown(
        f"<style>{file.read()}</style>",
        unsafe_allow_html=True
    )

# --------------------------------
# LOAD DATA
# --------------------------------

@st.cache_data
def get_data():

    movies = load_movies()
    ratings = load_ratings()

    stats = ratings.groupby("movieId").agg(
        average_rating=("rating", "mean"),
        rating_count=("rating", "count")
    ).reset_index()

    movies = movies.merge(
        stats,
        on="movieId",
        how="left"
    )

    movies["average_rating"] = movies["average_rating"].fillna(0)
    movies["rating_count"] = movies["rating_count"].fillna(0)

    return movies, ratings


movies, ratings = get_data()

# --------------------------------
# SESSION STATE
# --------------------------------

if "selected_movie" not in st.session_state:
    st.session_state.selected_movie = None

if "navigation" not in st.session_state:
    st.session_state.navigation = "Home"


def select_movie(movie_id):

    st.session_state.selected_movie = int(movie_id)
    st.session_state.navigation = "My Recommendations"


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("🎬 CineMatch")
st.sidebar.caption("Your Personal Movie Guide")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Discover Movies", "My Recommendations"],
    key="navigation"
)


# --------------------------------
# MOVIE DISPLAY
# --------------------------------

def show_movies(data):

    if data.empty:
        st.warning("No movies found.")
        return

    columns = st.columns(4)

    for index, (_, movie) in enumerate(data.iterrows()):

        with columns[index % 4]:

            with st.container(border=True):

                st.markdown("## 🎬")

                st.markdown(f"**{movie['title']}**")

                genres = str(movie["genres"]).replace("|", ", ")

                st.caption(genres)

                st.write(
                    f"⭐ {movie['average_rating']:.2f}"
                )

                st.caption(
                    f"{int(movie['rating_count'])} user ratings"
                )

                st.button(
                    "Recommend similar",
                    key=f"movie_{movie['movieId']}",
                    on_click=select_movie,
                    args=(movie["movieId"],)
                )


# --------------------------------
# RECOMMENDATION ALGORITHM
# --------------------------------

def get_recommendations(movie_id):

    selected = movies[
        movies["movieId"] == movie_id
    ]

    if selected.empty:
        return pd.DataFrame()

    selected_genres = set(
        selected.iloc[0]["genres"].split("|")
    )

    results = movies[
        movies["movieId"] != movie_id
    ].copy()

    def similarity(movie_genres):

        other_genres = set(
            str(movie_genres).split("|")
        )

        return (
            len(selected_genres & other_genres)
            / max(len(selected_genres), 1)
        )

    results["similarity"] = results["genres"].apply(
        similarity
    )

    results = results[
        results["similarity"] > 0
    ].copy()

    results = results.sort_values(
        ["similarity", "average_rating", "rating_count"],
        ascending=False
    )

    return results.head(12)


# =================================
# HOME PAGE
# =================================

if page == "Home":

    st.title("🎬 Welcome to CineMatch")

    st.subheader(
        "Discover Your Next Favorite Movie"
    )

    st.write(
        "Explore thousands of movies and find your next favorite."
    )

    st.divider()

    # Project statistics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "🎬 Total Movies",
        f"{len(movies):,}"
    )

    col2.metric(
        "👥 Total Users",
        f"{ratings['userId'].nunique():,}"
    )

    col3.metric(
        "⭐ Total Ratings",
        f"{len(ratings):,}"
    )

    col4.metric(
        "📊 Average Rating",
        f"{ratings['rating'].mean():.2f}"
    )

    st.divider()

    st.subheader("⭐ Top Rated Movies")

    top_movies = movies.sort_values(
        ["average_rating", "rating_count"],
        ascending=False
    ).head(12)

    show_movies(top_movies)


# =================================
# DISCOVER MOVIES
# =================================

elif page == "Discover Movies":

    st.title("🔎 Discover Movies")

    st.write(
        "Search through the movie collection."
    )

    query = st.text_input(
        "Search movie title",
        placeholder="Example: Toy Story"
    )

    if query:

        results = movies[
            movies["title"].str.contains(
                query,
                case=False,
                na=False,
                regex=False
            )
        ].head(40)

        st.success(
            f"{len(results)} movies found."
        )

        show_movies(results)

    else:

        st.info(
            "Enter a movie title to start searching."
        )


# =================================
# MY RECOMMENDATIONS
# =================================

elif page == "My Recommendations":

    st.title("✨ My Recommendations")

    movie_id = st.session_state.selected_movie

    if movie_id is None:

        st.info(
            "Choose a movie from Discover Movies first."
        )

    else:

        selected = movies[
            movies["movieId"] == movie_id
        ]

        if not selected.empty:

            movie = selected.iloc[0]

            st.subheader(
                f"🎬 {movie['title']}"
            )

            st.write(
                f"**Genres:** {str(movie['genres']).replace('|', ', ')}"
            )

            st.write(
                f"**Average Rating:** ⭐ {movie['average_rating']:.2f}"
            )

            st.write(
                f"**User Ratings:** {int(movie['rating_count'])}"
            )

            st.divider()

            st.subheader(
                "Movies You May Like"
            )

            recommendations = get_recommendations(
                movie_id
            )

            show_movies(recommendations)


# =================================
# FOOTER
# =================================

st.divider()

st.caption(
    "CineMatch | Movie Recommendation System"
)

st.caption(
    "Powered by MovieLens Dataset and TMDB"
)
