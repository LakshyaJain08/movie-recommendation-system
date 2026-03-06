from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy
import joblib


class SVDRecommender:

    def __init__(self, config):
        self.model = SVD(
            n_factors=config["n_factors"],
            lr_all=config["lr_all"],
            reg_all=config["reg_all"]
        )

    def train(self, df):

        reader = Reader(rating_scale=(1, 5))

        data = Dataset.load_from_df(
            df[["user_id", "movie_id", "rating"]],
            reader
        )

        trainset, testset = train_test_split(data, test_size=0.2)

        self.model.fit(trainset)

        predictions = self.model.test(testset)

        rmse = accuracy.rmse(predictions)
        mae = accuracy.mae(predictions)

        return rmse, mae

    def save(self):
        joblib.dump(self.model, "models/svd_model.pkl")