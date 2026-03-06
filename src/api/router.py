from fastapi import APIRouter
import pandas as pd
from src.models.predict import recommend

router = APIRouter()

df = pd.read_parquet("data/processed/merged.parquet")

@router.get("/recommend/{user_id}")
def recommend_movies(user_id: int):
    recs = recommend(user_id, df)
    return {"recommendations": recs}