import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from src.data import clean_data, PRICE_CAP
from src.features import FeatureEngineer, haversine


def _sample():
    return pd.DataFrame({"longitude": [-122.4, -118.2], "latitude": [37.8, 34.0],
                         "housing_median_age": [20, 30], "total_rooms": [1000, 2000],
                         "total_bedrooms": [200, np.nan], "population": [500, 900],
                         "households": [200, 400], "median_income": [5.0, 3.0],
                         "ocean_proximity": ["NEAR BAY", "<1H OCEAN"],
                         "median_house_value": [300000, PRICE_CAP]})


def test_clean_data_drops_capped_prices():
    out = clean_data(_sample())
    assert len(out) == 1 and (out["median_house_value"] < PRICE_CAP).all()


def test_haversine_la_to_sf_about_560km():
    assert 540 < haversine(34.05, -118.24, 37.77, -122.42) < 580


def test_feature_engineer_adds_columns():
    X = _sample().drop(columns="median_house_value")
    out = FeatureEngineer(n_clusters=2).fit(X).transform(X)
    for c in ["rooms_per_household", "min_city_dist", "geo_cluster", "dist_SF"]:
        assert c in out.columns
    assert out.loc[0, "rooms_per_household"] == 5.0


def test_api_predict():
    from api.main import app
    r = TestClient(app).post("/predict", json={})
    assert r.status_code == 200
    d = r.json()
    assert d["interval_90_low"] < d["predicted_price"] < d["interval_90_high"]


def test_api_rejects_bad_input():
    from api.main import app
    assert TestClient(app).post("/predict", json={"latitude": 80}).status_code == 422
