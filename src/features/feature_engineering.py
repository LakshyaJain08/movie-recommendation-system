def add_time_features(df):
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    return df