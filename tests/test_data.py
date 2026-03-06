# tests/test_data.py

import pandas as pd
from src.data.parse_data import parse_ratings
from src.data.preprocess import load_movies


def test_parse_ratings():

    df = parse_ratings("data/raw/ratings.txt")

    # Check dataframe type
    assert isinstance(df, pd.DataFrame)

    # Check required columns
    assert "user_id" in df.columns
    assert "movie_id" in df.columns
    assert "rating" in df.columns
    assert "date" in df.columns

    # Ratings should be between 1 and 5
    assert df["rating"].min() >= 1
    assert df["rating"].max() <= 5


def test_load_movies():

    movies = load_movies("data/raw/movie_titles_1_.csv")

    assert isinstance(movies, pd.DataFrame)

    assert "movie_id" in movies.columns
    assert "title" in movies.columns