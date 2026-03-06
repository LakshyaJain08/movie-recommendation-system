import pandas as pd


def load_movies(path):

    df = pd.read_csv(
        path,
        header=None,
        names=["movie_id", "year", "title"],
        encoding="latin-1",
        engine="python",
        on_bad_lines="skip"
    )

    df["movie_id"] = df["movie_id"].astype(int)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    return df


def merge_data(ratings_df, movies_df):

    df = ratings_df.merge(
        movies_df,
        on="movie_id",
        how="left"
    )

    return df