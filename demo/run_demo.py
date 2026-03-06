import sys
sys.path.append("../")

import pandas as pd
import joblib


print("\nLoading model and dataset...\n")

# Load trained model
model = joblib.load("../models/svd_model.pkl")

# Load dataset
df = pd.read_parquet("../data/processed/merged.parquet")

print("Model and dataset loaded successfully!\n")


def recommend_movies(user_id, model, df, n=10):

    all_movies = df["movie_id"].unique()

    rated_movies = df[df["user_id"] == user_id]["movie_id"].values

    movies_to_predict = [m for m in all_movies if m not in rated_movies]

    predictions = []

    for movie in movies_to_predict:

        pred = model.predict(user_id, movie)

        predictions.append((movie, pred.est))

    predictions.sort(key=lambda x: x[1], reverse=True)

    top_movies = predictions[:n]

    result = pd.DataFrame(top_movies, columns=["movie_id","predicted_rating"])

    result = result.merge(
        df[["movie_id","title"]].drop_duplicates(),
        on="movie_id",
        how="left"
    )

    return result


def recommend_for_custom_user(new_user_ratings, model, df, n=10):

    import pandas as pd

    # Create movie lookup table
    movie_map = df[["movie_id", "title"]].drop_duplicates()

    custom_ratings = []

    for title, rating in new_user_ratings.items():

        title_clean = title.lower().strip()

        # Search movie using partial match
        match = movie_map[
            movie_map["title"].str.lower().str.contains(title_clean, na=False)
        ]

        if len(match) == 0:

            print(f"\nMovie not found: {title}")

            # Show suggestions
            suggestions = movie_map[
                movie_map["title"].str.lower().str.contains(title_clean[:3], na=False)
            ].head(5)

            if len(suggestions) > 0:
                print("Did you mean:")
                for t in suggestions["title"]:
                    print(" -", t)

            continue

        # Take first matched movie
        movie_id = match.iloc[0]["movie_id"]

        custom_ratings.append((movie_id, rating))


    if len(custom_ratings) == 0:
        print("\nNo valid movies entered.")
        return pd.DataFrame()


    # Fake user id for prediction
    user_id = "new_user"

    predictions = []

    all_movies = df["movie_id"].unique()

    rated_movies = [m for m, _ in custom_ratings]

    movies_to_predict = [m for m in all_movies if m not in rated_movies]

    for movie in movies_to_predict:

        pred = model.predict(user_id, movie)

        predictions.append((movie, pred.est))


    # Sort predicted ratings
    predictions.sort(key=lambda x: x[1], reverse=True)

    top_movies = predictions[:n]

    result = pd.DataFrame(top_movies, columns=["movie_id", "predicted_rating"])


    # Merge movie titles
    result = result.merge(
        df[["movie_id", "title"]].drop_duplicates(),
        on="movie_id",
        how="left"
    )

    # Remove missing titles
    result = result[result["title"].notna()]

    return result[["title", "predicted_rating"]]


print("Movie Recommendation Demo")
print("-----------------------------------")

print("1 → Existing user recommendations")
print("2 → Custom user ratings")

choice = input("\nSelect option: ")

if choice == "1":

    user_id = int(input("\nEnter user id: "))

    print("\nGenerating recommendations...\n")

    recs = recommend_movies(user_id, model, df)

    print(recs[["title","predicted_rating"]])


elif choice == "2":

    print("\nEnter movies and ratings (type 'done' to finish)\n")

    new_user_ratings = {}

    while True:

        movie = input("Movie title: ")

        if movie.lower() == "done":
            break

        rating = float(input("Rating (1-5): "))

        new_user_ratings[movie] = rating

    print("\nGenerating recommendations...\n")

    recs = recommend_for_custom_user(new_user_ratings, model, df)

    print(recs[["title","predicted_rating"]])