"""
Aqario (عقاريو) Real Estate Valuation API — FastAPI Backend.

Endpoints:
- GET  /health   -> Service health check
- GET  /options  -> All 27 Egyptian governorates + North Coast, cities, districts, compounds, amenities
- POST /predict  -> Predict sale or monthly rent price, fair range (P15-P85), and price per m²
- GET  /docs     -> Interactive Swagger API documentation
"""

import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model_loader import load_model_artifact

BASE_DIR = Path(__file__).resolve().parent
OPTIONS_PATH = BASE_DIR / "options_v2.json"

artifact = load_model_artifact(BASE_DIR)
options = json.loads(OPTIONS_PATH.read_text(encoding="utf-8"))

app = FastAPI(
    title="Aqario Real Estate Valuation API",
    description="AI-powered property sale & monthly rent price estimation across all 27 Egyptian governorates + North Coast.",
    version="2.0.0",
)

# Allow Aqario frontend (React / Next.js / HTML / Flutter) to call this API directly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    listing_type: Literal["sell", "rent"] = Field(default="sell", description="Transaction type: 'sell' or 'rent'")
    property_type: str = Field(default="Apartment", description="Property type (e.g., Apartment, Villa, Chalet)")
    region: str = Field(default="Cairo", description="Governorate / Region name from /options")
    city: str = Field(default="New Cairo City", description="City name under the selected region")
    district: str = Field(default="The 5th Settlement", description="District name (or 'Other')")
    compound: str = Field(default="Mivida", description="Compound name (or 'Standalone')")
    size: float = Field(default=150.0, ge=15, le=5000, description="Property area in square meters (m²)")
    bedrooms: int = Field(default=3, ge=0, le=15, description="Number of bedrooms")
    bathrooms: int = Field(default=2, ge=1, le=15, description="Number of bathrooms")
    is_furnished: bool = Field(default=False, description="Whether the property is furnished")
    amenities: list[str] = Field(
        default_factory=lambda: ["AC", "BA", "CP", "SE"],
        description="List of amenity codes from /options (e.g., AC, BA, CP, SE, SP, PG, SY)",
    )


class PredictionResponse(BaseModel):
    listing_type: Literal["sell", "rent"]
    currency: str = "EGP"
    period: Literal["one_time", "monthly"]
    estimated_price_egp: int
    min_price_egp: int
    max_price_egp: int
    price_per_sqm_egp: int
    distance_to_cairo_center_km: float
    is_geographic_estimate: bool
    model_r2: float
    model_medape_pct: float


def resolve_geo(region: str, city: str, district: str) -> tuple[float, float, float, bool]:
    regions_map = options["regions"]
    reg_info = regions_map.get(region)
    if reg_info is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown region '{region}'. Call GET /options for valid region names.",
        )

    is_geo_fallback = not bool(reg_info.get("in_dataset", False))
    cities_map = reg_info["cities"]
    city_info = cities_map.get(city) or next(iter(cities_map.values()))
    districts_map = city_info["districts"]
    dist_info = districts_map.get(district) or next(iter(districts_map.values()))

    return (
        float(dist_info["lat"]),
        float(dist_info["lon"]),
        float(dist_info["distance_km"]),
        is_geo_fallback,
    )


@app.get("/")
def root():
    return {
        "service": "Aqario Real Estate Valuation API",
        "version": "2.0.0",
        "docs": "/docs",
        "endpoints": ["GET /health", "GET /options", "POST /predict"],
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": ["sell", "rent"],
        "governorates_count": len(options["region_order"]),
    }


@app.get("/options")
def get_options():
    return options


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    lat, lon, dist_km, is_geo_fallback = resolve_geo(req.region, req.city, req.district)
    market_sector = options["property_type_sector"].get(req.property_type, "Residential")

    amenity_keys = options["top_amenity_keys"]
    valid_selected = {code for code in req.amenities if code in amenity_keys}

    row_dict = {
        "property_type": req.property_type,
        "market_sector": market_sector,
        "region": req.region,
        "city": req.city,
        "district": req.district or "Other",
        "compound": req.compound or "Standalone",
        "size": float(req.size),
        "bedrooms": int(req.bedrooms),
        "bathrooms": int(req.bathrooms),
        "latitude": lat,
        "longitude": lon,
        "distance_to_center_km": dist_km,
        "amenity_rank": len(valid_selected),
        "is_furnished": int(req.is_furnished),
        "is_compound": int((req.compound or "Standalone") != "Standalone"),
        "rooms_total": int(req.bedrooms + req.bathrooms),
        "size_per_room": float(req.size) / (req.bedrooms + 1.0),
        "bath_bed_ratio": float(req.bathrooms) / (req.bedrooms + 1.0),
    }
    for code in amenity_keys:
        row_dict[f"am_{code}"] = int(code in valid_selected)

    row_df = pd.DataFrame([row_dict])[artifact["feature_cols"]]
    bundle = artifact[req.listing_type]
    size = float(req.size)

    if bundle.get("target_mode") == "log_price_per_sqm":
        point = float(np.exp(bundle["point"].predict(row_df)[0]) * size)
        low = float(np.exp(bundle["low"].predict(row_df)[0]) * size)
        high = float(np.exp(bundle["high"].predict(row_df)[0]) * size)
    else:
        point = float(bundle["point"].predict(row_df)[0])
        low = float(bundle["low"].predict(row_df)[0])
        high = float(bundle["high"].predict(row_df)[0])

    low = max(1.0, min(low, point * 0.94))
    high = max(high, point * 1.06)
    metrics = options["metrics"][req.listing_type]

    return PredictionResponse(
        listing_type=req.listing_type,
        currency="EGP",
        period="one_time" if req.listing_type == "sell" else "monthly",
        estimated_price_egp=int(round(point)),
        min_price_egp=int(round(low)),
        max_price_egp=int(round(high)),
        price_per_sqm_egp=int(round(point / max(size, 1.0))),
        distance_to_cairo_center_km=round(dist_km, 2),
        is_geographic_estimate=is_geo_fallback,
        model_r2=float(metrics["r2"]),
        model_medape_pct=float(metrics["medape_pct"]),
    )
