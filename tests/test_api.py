"""Pytest suite for the MP017 FastAPI prediction service using synthetic in-memory data."""
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.main import FEATURES, app, get_model


def _build_synthetic_pipeline() -> Pipeline:
    """Train a lightweight in-memory pipeline on synthetic data (no CSV files needed)."""
    synthetic_rows = [
        {
            "distance_to_campus_km": 2.0,
            "room_area_sqft": 120.0,
            "sharing": 2,
            "meals_per_day": 2,
            "building_age_yr": 5.0,
            "wifi_mbps": 100.0,
            "furnishing": "semi",
            "locality": "Sector East",
            "rent_rs": 9500.0,
        },
        {
            "distance_to_campus_km": 8.5,
            "room_area_sqft": 200.0,
            "sharing": 1,
            "meals_per_day": 3,
            "building_age_yr": 10.0,
            "wifi_mbps": 200.0,
            "furnishing": "full",
            "locality": "Sector West",
            "rent_rs": 14500.0,
        },
        {
            "distance_to_campus_km": 15.0,
            "room_area_sqft": 300.0,
            "sharing": 3,
            "meals_per_day": 1,
            "building_age_yr": 18.0,
            "wifi_mbps": 50.0,
            "furnishing": "unfurnished",
            "locality": "Market Side",
            "rent_rs": 8000.0,
        },
        {
            "distance_to_campus_km": 5.0,
            "room_area_sqft": 160.0,
            "sharing": 2,
            "meals_per_day": 2,
            "building_age_yr": 3.0,
            "wifi_mbps": 150.0,
            "furnishing": "full",
            "locality": "Sector East",
            "rent_rs": 12000.0,
        },
    ]
    df = pd.DataFrame(synthetic_rows)
    numeric_cols = [
        "distance_to_campus_km",
        "room_area_sqft",
        "sharing",
        "meals_per_day",
        "building_age_yr",
        "wifi_mbps",
    ]
    categorical_cols = ["furnishing", "locality"]

    prep = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )
    pipe = Pipeline([("prep", prep), ("model", Ridge(alpha=1.0))])
    pipe.fit(df[FEATURES], df["rent_rs"])
    return pipe


@pytest.fixture()
def client():
    """Provide a TestClient backed by an in-memory synthetic model."""
    synthetic_model = _build_synthetic_pipeline()
    app.dependency_overrides[get_model] = lambda: synthetic_model
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _valid_payload(**overrides) -> dict:
    payload = {
        "distance_to_campus_km": 6.5,
        "room_area_sqft": 180.0,
        "sharing": 2,
        "meals_per_day": 2,
        "building_age_yr": 8.0,
        "wifi_mbps": 120.0,
        "furnishing": "semi",
        "locality": "Sector East",
    }
    payload.update(overrides)
    return payload


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_payload(client: TestClient) -> None:
    response = client.post("/predict", json=_valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)


def test_predict_boundary_values_allowed(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json=_valid_payload(distance_to_campus_km=20.0, room_area_sqft=40.0),
    )
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)


def test_predict_rejects_distance_over_20(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json=_valid_payload(distance_to_campus_km=20.1),
    )
    assert response.status_code == 422


def test_predict_rejects_room_area_under_40(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json=_valid_payload(room_area_sqft=39.9),
    )
    assert response.status_code == 422


def test_predict_loads_model_from_env_path(tmp_path, monkeypatch) -> None:
    model_file = tmp_path / "synthetic_model.joblib"
    joblib.dump(_build_synthetic_pipeline(), model_file)
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    app.dependency_overrides.clear()
    app.state.model = None

    with TestClient(app) as test_client:
        response = test_client.post("/predict", json=_valid_payload())
        assert response.status_code == 200
        assert isinstance(response.json()["prediction"], float)

