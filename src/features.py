"""Feature engineering (đặt trong Pipeline để KMeans chỉ học từ tập train)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Các thành phố lớn (lat, lon) để tính khoảng cách
CITIES = {"LA": (34.05, -118.24), "SF": (37.77, -122.42), "SD": (32.72, -117.16),
          "SJ": (37.34, -121.89), "SAC": (38.58, -121.49)}

NUM_COLS = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
            "population", "households", "median_income", "rooms_per_household",
            "bedrooms_ratio", "pop_per_household", "income_per_room", "min_city_dist",
            "dist_LA", "dist_SF", "dist_SD", "dist_SJ", "dist_SAC"]
CAT_COLS = ["ocean_proximity", "geo_cluster"]


def haversine(lat1, lon1, lat2, lon2):
    """Khoảng cách (km) giữa hai điểm trên mặt cầu."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Tạo đặc trưng tỷ lệ, khoảng cách tới thành phố lớn và cụm địa lý (KMeans)."""

    def __init__(self, n_clusters: int = 15, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        self.kmeans_ = KMeans(self.n_clusters, n_init=10, random_state=self.random_state)
        self.kmeans_.fit(X[["latitude", "longitude"]])
        return self

    def transform(self, X):
        X = X.copy()
        X["rooms_per_household"] = X["total_rooms"] / X["households"]
        X["bedrooms_ratio"] = X["total_bedrooms"] / X["total_rooms"]   # NaN nếu thiếu -> imputer xử lý
        X["pop_per_household"] = X["population"] / X["households"]
        X["income_per_room"] = X["median_income"] / X["rooms_per_household"]
        dists = []
        for name, (la, lo) in CITIES.items():
            X[f"dist_{name}"] = haversine(X["latitude"], X["longitude"], la, lo)
            dists.append(f"dist_{name}")
        X["min_city_dist"] = X[dists].min(axis=1)
        X["geo_cluster"] = self.kmeans_.predict(X[["latitude", "longitude"]]).astype(str)
        return X


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    return ColumnTransformer([
        ("num", num, NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
