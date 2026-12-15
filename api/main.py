"""FastAPI.  Chạy:  uvicorn api.main:app --reload"""
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.predict import predict_price

app = FastAPI(title="California House Price API", version="1.0")


class House(BaseModel):
    longitude: float = Field(-122.23, ge=-125, le=-114)
    latitude: float = Field(37.88, ge=32, le=42.5)
    housing_median_age: float = Field(30, ge=1, le=60)
    total_rooms: float = Field(2000, gt=0)
    total_bedrooms: float | None = Field(400, gt=0)
    population: float = Field(1000, gt=0)
    households: float = Field(350, gt=0)
    median_income: float = Field(4.0, gt=0, description="Đơn vị: chục nghìn USD")
    ocean_proximity: Literal["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"] = "NEAR BAY"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(h: House):
    return predict_price(h.model_dump())
