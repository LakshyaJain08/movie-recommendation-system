import os
import optuna
import mlflow
import pandas as pd

from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

from src.utils.helpers import load_config
from src.utils.logger import get_logger
from src.data.parse_data import parse_ratings
from src.data.preprocess import load_movies, merge_data

logger = get_logger("train_svd")


# ==============================
# DATA LOADING
# ==============================

def load_data(config):

    logger.info("Parsing ratings file")
    ratings_df = parse_ratings(config["data"]["raw_ratings_path"])

    logger.info("Loading movie metadata")
    movies_df = load_movies(config["data"]["raw_movies_path"])

    logger.info("Merging datasets")
    df = merge_data(ratings_df, movies_df)

    os.makedirs(config["data"]["processed_path"], exist_ok=True)

    df.to_parquet(
        os.path.join(
            config["data"]["processed_path"],
            "merged.parquet"
        )
    )

    return df


# ==============================
# OPTUNA OBJECTIVE
# ==============================

def objective(trial, df):

    reader = Reader(rating_scale=(1, 5))

    data = Dataset.load_from_df(
        df[["user_id", "movie_id", "rating"]],
        reader
    )

    trainset, testset = train_test_split(data, test_size=0.2)

    n_factors = trial.suggest_int("n_factors", 50, 200)

    lr_all = trial.suggest_float("lr_all", 0.002, 0.01)

    reg_all = trial.suggest_float("reg_all", 0.01, 0.1)

    n_epochs = trial.suggest_int("n_epochs", 15, 40)

    model = SVD(
        n_factors=n_factors,
        lr_all=lr_all,
        reg_all=reg_all,
        n_epochs=n_epochs
    )

    model.fit(trainset)

    predictions = model.test(testset)

    rmse = accuracy.rmse(predictions, verbose=False)

    return rmse


# ==============================
# TRAIN FINAL MODEL
# ==============================

def train_best_model(df, best_params):

    logger.info("Training final model with best parameters")

    reader = Reader(rating_scale=(1, 5))

    data = Dataset.load_from_df(
        df[["user_id", "movie_id", "rating"]],
        reader
    )

    trainset, testset = train_test_split(data, test_size=0.2)

    model = SVD(**best_params)

    model.fit(trainset)

    predictions = model.test(testset)

    rmse = accuracy.rmse(predictions)

    mae = accuracy.mae(predictions)

    return model, rmse, mae


# ==============================
# MAIN PIPELINE
# ==============================

def main():

    config = load_config()

    logger.info("Loading dataset")

    df = load_data(config)

    logger.info("Starting Optuna optimization")

    study = optuna.create_study(
        direction="minimize"
    )

    study.optimize(
        lambda trial: objective(trial, df),
        n_trials=20
    )

    best_params = study.best_params

    logger.info(f"Best parameters: {best_params}")

    with mlflow.start_run():

        model, rmse, mae = train_best_model(df, best_params)

        os.makedirs("models", exist_ok=True)

        model_path = "models/svd_model.pkl"

        import joblib
        joblib.dump(model, model_path)

        mlflow.log_params(best_params)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)

        mlflow.log_artifact(model_path)

    logger.info("Training completed")


if __name__ == "__main__":
    main()