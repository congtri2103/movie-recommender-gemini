from pathlib import Path
import sys

import pandas as pd
import streamlit as st

# Add project/src to Python import path
PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from config import load_config
from data import load_movies, load_ratings_file
from recommender import Recommender, build_model

# Import modules to register the five models
import baselines
import content_based
import knn
import svd


st.set_page_config(
    page_title="Movie Recommender",
    page_icon="ðŸŽ¬",
    layout="wide",
)

st.title("ðŸŽ¬ Movie Recommender System")
st.write("Explore movie recommendations using five recommendation methods.")

MODEL_LABELS = {
    "popularity": "Popularity",
    "content_based": "Content-Based",
    "user_knn": "User-KNN",
    "item_knn": "Item-KNN",
    "svd": "SVD",
}


@st.cache_data
def load_dataset(data_dir):
    root = Path(data_dir)

    ratings = load_ratings_file(root / "u.data")
    movies = load_movies(root)

    unknown_ids = set(ratings["movie_id"]) - set(movies["movie_id"])
    if unknown_ids:
        raise ValueError(
            f"Some movie IDs are missing from u.item: {sorted(unknown_ids)[:10]}"
        )

    return ratings, movies


@st.cache_resource
def load_fitted_model(data_dir, model_name):
    config = load_config()
    ratings, movies = load_dataset(data_dir)

    model = build_model(model_name, config)
    model.fit(ratings, movies)

    return model


def movie_title(movie_id, movies):
    matches = movies.loc[movies["movie_id"] == movie_id, "title"]
    return matches.iloc[0] if not matches.empty else f"Movie {movie_id}"


# Sidebar
st.sidebar.header("Settings")

data_dir = st.sidebar.text_input(
    "MovieLens data directory",
    value="data/ml-100k",
)

if not (Path(data_dir) / "u.data").is_file() or not (
    Path(data_dir) / "u.item"
).is_file():
    st.warning(
        "MovieLens data not found. Please provide a folder containing "
        "both u.data and u.item."
    )
    st.info(
        "The application code is ready, but real recommendations require "
        "the MovieLens 100K dataset."
    )
    st.stop()

try:
    ratings, movies = load_dataset(data_dir)
except Exception as error:
    st.error(f"Could not load dataset: {error}")
    st.stop()

model_name = st.sidebar.selectbox(
    "Choose recommendation method",
    options=list(MODEL_LABELS),
    format_func=lambda name: MODEL_LABELS[name],
)

with st.spinner(f"Training {MODEL_LABELS[model_name]}..."):
    try:
        model = load_fitted_model(data_dir, model_name)
    except Exception as error:
        st.error(f"Could not train model: {error}")
        st.stop()

st.success(f"{MODEL_LABELS[model_name]} is ready.")

# Recommendation section
st.header("1. Top 10 recommendations")

user_ids = sorted(ratings["user_id"].unique().tolist())

selected_user = st.selectbox(
    "Select a user",
    options=user_ids,
)

if st.button("Recommend movies", type="primary"):
    recommendations = model.recommend(int(selected_user), k=10)

    if not recommendations:
        st.info("No unrated movies available for this user.")
    else:
        result = pd.DataFrame(
            [
                {
                    "Movie ID": movie_id,
                    "Movie title": movie_title(movie_id, movies),
                    "Score": round(score, 4),
                }
                for movie_id, score in recommendations
            ]
        )
        st.dataframe(result, use_container_width=True, hide_index=True)

history = ratings[ratings["user_id"] == selected_user].merge(
    movies[["movie_id", "title"]],
    on="movie_id",
    how="left",
)

with st.expander(f"View rating history of User {selected_user}"):
    st.dataframe(
        history[["movie_id", "title", "rating"]].sort_values(
            "rating", ascending=False
        ),
        use_container_width=True,
        hide_index=True,
    )

st.divider()

# Similar movies section
st.header("2. Find similar movies")

selected_movie = st.selectbox(
    "Choose a movie",
    options=movies["movie_id"].tolist(),
    format_func=lambda movie_id: movie_title(movie_id, movies),
)

if st.button("Find similar movies"):
    if type(model).similar_items is Recommender.similar_items:
        st.info(
            "This recommendation method does not provide a similar-movies "
            "function. Try Content-Based, Item-KNN, or SVD."
        )
    else:
        try:
            similar = model.similar_items(int(selected_movie), k=10)

            if not similar:
                st.info("No similar movies found.")
            else:
                result = pd.DataFrame(
                    [
                        {
                            "Movie ID": movie_id,
                            "Movie title": movie_title(movie_id, movies),
                            "Similarity": round(score, 4),
                        }
                        for movie_id, score in similar
                    ]
                )
                st.dataframe(
                    result,
                    use_container_width=True,
                    hide_index=True,
                )
        except (NotImplementedError, KeyError, ValueError) as error:
            st.warning(f"Could not find similar movies: {error}")

st.divider()
st.caption("Movie Recommender System | MovieLens 100K")
