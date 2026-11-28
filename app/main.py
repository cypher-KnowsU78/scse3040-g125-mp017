"""FastAPI prediction service for MP017: PG Room Rent (Lucknow)."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "model.joblib"

FEATURES = [
    "distance_to_campus_km",
    "room_area_sqft",
    "sharing",
    "meals_per_day",
    "building_age_yr",
    "wifi_mbps",
    "furnishing",
    "locality",
]


class RentPredictionRequest(BaseModel):
    """Input features for PG room rent prediction with client validation rules."""

    distance_to_campus_km: float = Field(..., ge=0, le=20)
    room_area_sqft: float = Field(..., ge=40)
    sharing: int = Field(..., ge=1)
    meals_per_day: int = Field(..., ge=0)
    building_age_yr: float = Field(..., ge=0)
    wifi_mbps: float = Field(..., ge=0)
    furnishing: str = Field(..., min_length=1)
    locality: str = Field(..., min_length=1)


class RentPredictionResponse(BaseModel):
    """Prediction response schema."""

    prediction: float


def load_model_from_disk(model_path: Path | None = None) -> Any:
    """Load the serialized scikit-learn pipeline from disk."""
    path = model_path or Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact not found at {path}",
        )
    return joblib.load(path)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Preload the model artifact on startup if available."""
    path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    if path.exists():
        application.state.model = joblib.load(path)
    else:
        application.state.model = None
    yield


app = FastAPI(
    title="MP017 PG Room Rent Predictor",
    version="1.0.0",
    lifespan=lifespan,
)


def get_model() -> Any:
    """Return the cached model, loading from disk on first request if needed."""
    model = getattr(app.state, "model", None)
    if model is None:
        model = load_model_from_disk()
        app.state.model = model
    return model


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and readiness health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=RentPredictionResponse)
def predict(
    payload: RentPredictionRequest,
    model: Any = Depends(get_model),
) -> RentPredictionResponse:
    """Predict PG room rent in INR from validated room and location features."""
    input_df = pd.DataFrame([payload.model_dump()], columns=FEATURES)
    pred_value = float(model.predict(input_df)[0])
    return RentPredictionResponse(prediction=pred_value)
