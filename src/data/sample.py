import pandas as pd
import os

def create_sample(df, frac=0.1):

    os.makedirs("data/interim", exist_ok=True)

    sample = df.sample(frac=frac, random_state=42)

    sample.to_parquet(
        "data/interim/sampled_data.parquet",
        index=False
    )

    return sample