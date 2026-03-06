import pandas as pd
from tqdm import tqdm
import os


def fast_parse_ratings(file_path, output_path="data/processed/ratings.parquet", chunk_size=500000):
    
    os.makedirs("data/processed", exist_ok=True)

    rows = []
    movie_id = None
    chunks = []

    with open(file_path, "r") as f:
        for line in tqdm(f):

            # Movie ID line
            if line.endswith(":\n"):
                movie_id = int(line[:-2])
                continue

            user, rating, date = line.strip().split(",")

            rows.append((int(user), movie_id, int(rating), date))

            # When chunk is full → convert to dataframe
            if len(rows) >= chunk_size:

                chunk_df = pd.DataFrame(
                    rows,
                    columns=["user_id", "movie_id", "rating", "date"]
                )

                chunk_df["date"] = pd.to_datetime(chunk_df["date"])

                chunks.append(chunk_df)

                rows = []

    # last remaining rows
    if rows:
        chunk_df = pd.DataFrame(
            rows,
            columns=["user_id", "movie_id", "rating", "date"]
        )

        chunk_df["date"] = pd.to_datetime(chunk_df["date"])

        chunks.append(chunk_df)

    df = pd.concat(chunks, ignore_index=True)

    df.to_parquet(output_path, index=False)

    return df