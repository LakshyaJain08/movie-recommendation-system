from sklearn.preprocessing import LabelEncoder
import joblib

def encode_ids(df):
    user_encoder = LabelEncoder()
    movie_encoder = LabelEncoder()

    df["user"] = user_encoder.fit_transform(df["user_id"])
    df["movie"] = movie_encoder.fit_transform(df["movie_id"])

    joblib.dump(
        (user_encoder, movie_encoder),
        "models/encoders.pkl"
    )

    return df, user_encoder, movie_encoder