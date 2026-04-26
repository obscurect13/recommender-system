from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from src.inference import recommend

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok"}


class RecommendationRequest(BaseModel):
    selected_movies: List[str]
    genres_filter: Optional[List[str]] = None  # Optional genre filter


@app.post("/recommend")
def get_recommendations(request: RecommendationRequest):
    try:
        recs = recommend(
            selected_movies=request.selected_movies,
            genres_filter=request.genres_filter
        )
        return {"recommendations": recs}
    except Exception as e:
        logger.error("Prediction failed: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
