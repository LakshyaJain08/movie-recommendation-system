from fastapi import FastAPI
from src.api.router import router

app = FastAPI(title="Movie Recommendation API")

app.include_router(router)