import torch
from torch.utils.data import Dataset, DataLoader
from src.features.encoders import encode_ids
from src.models.ncf_model import NCF
from src.utils.helpers import load_config
import pandas as pd

class MovieDataset(Dataset):
    def __init__(self, df):
        self.users = torch.tensor(df["user"].values)
        self.movies = torch.tensor(df["movie"].values)
        self.ratings = torch.tensor(df["rating"].values, dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.movies[idx], self.ratings[idx]

def train(df):

    config = load_config()
    df, _, _ = encode_ids(df)

    dataset = MovieDataset(df)
    loader = DataLoader(
        dataset,
        batch_size=config["model"]["ncf"]["batch_size"],
        shuffle=True
    )

    model = NCF(
        n_users=df["user"].nunique(),
        n_movies=df["movie"].nunique(),
        embedding_dim=config["model"]["ncf"]["embedding_dim"]
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=config["model"]["ncf"]["lr"])
    criterion = torch.nn.MSELoss()

    for epoch in range(config["model"]["ncf"]["epochs"]):
        for users, movies, ratings in loader:
            preds = model(users, movies)
            loss = criterion(preds, ratings)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch} Loss: {loss.item()}")

    torch.save(model.state_dict(), "models/ncf_model.pth")