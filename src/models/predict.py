import joblib
import pandas as pd

def recommend(user_id, df, top_n=10):

    model = joblib.load("models/svd_model.pkl")

    all_movies = df["movie_id"].unique()
    watched = df[df["user_id"] == user_id]["movie_id"].values

    unseen = [m for m in all_movies if m not in watched]

    predictions = [
        (m, model.predict(user_id, m).est)
        for m in unseen[:500]
    ]

    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:top_n]