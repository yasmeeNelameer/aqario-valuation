"""
Train and benchmark improved Egypt Real Estate Price Estimator models (v2).

Follows ML best practices:
- Strict train / validation / test split BEFORE fitting any preprocessing/encoders.
- Cleans contradictory rows (rent labeled as sell) and extreme price/sqm outliers.
- Benchmarks Baseline (Median), Ridge, RandomForest (legacy feature set), and
  HistGradientBoostingRegressor (log-price + district/compound/coordinates/amenities).
- Trains dedicated Sell and Monthly Rent models + calibrated P15/P85 quantile models
  for realistic price range intervals.
- Exports model_v2.joblib and options_v2.json covering all 27 Egyptian governorates
  (+ North Coast).
"""

import ast
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cleaned_all_egypt.csv"
LEGACY_MODEL_PATH = BASE_DIR / "model.pkl"
MODEL_OUT_PATH = BASE_DIR / "model_v2.joblib"
OPTIONS_OUT_PATH = BASE_DIR / "options_v2.json"
REPORT_OUT_PATH = BASE_DIR / "training_report.json"

CAIRO_CENTER = (30.0444, 31.2357)

# Standardized amenity codes from PropertyFinder Egypt
AMENITY_CODES = {
    "AC": {"en": "Central A/C", "ar": "تكييف مركزي"},
    "BA": {"en": "Balcony", "ar": "بلكونة"},
    "CP": {"en": "Covered Parking", "ar": "جراج مغطى"},
    "SE": {"en": "24/7 Security", "ar": "أمن وحراسة"},
    "SP": {"en": "Shared Pool", "ar": "حمام سباحة مشترك"},
    "PP": {"en": "Private Pool", "ar": "حمام سباحة خاص"},
    "PG": {"en": "Private Garden", "ar": "حديقة خاصة"},
    "SY": {"en": "Shared Gym", "ar": "جيم مشترك"},
    "SS": {"en": "Shared Spa", "ar": "سبا مشترك"},
    "BK": {"en": "Kitchen Appliances", "ar": "أجهزة مطبخ"},
    "BW": {"en": "Built-in Wardrobes", "ar": "دواليب مدمجة"},
    "WC": {"en": "Walk-in Closet", "ar": "غرفة ملابس"},
    "MR": {"en": "Maid's Room", "ar": "غرفة مربية"},
    "ST": {"en": "Study / Storage", "ar": "غرفة مكتب / مخزن"},
    "VW": {"en": "Water View", "ar": "إطلالة على مياه / بحيرة"},
    "BL": {"en": "Landmark View", "ar": "إطلالة مميزة"},
    "LB": {"en": "Building Lobby", "ar": "مدخل / لوبي فندقي"},
    "CO": {"en": "Concierge", "ar": "خدمة كونسيرج"},
    "AN": {"en": "Pets Allowed", "ar": "يسمح بالحيوانات الأليفة"},
    "CR": {"en": "Conference Room", "ar": "غرفة اجتماعات"},
}

TOP_AMENITY_KEYS = [
    "AC", "BA", "CP", "SE", "SP", "PP", "PG", "SY", "BK", "BW", "MR", "VW", "BL", "LB", "CO", "AN"
]

# Arabic labels for all 27 Egyptian governorates + North Coast
REGION_AR_MAP = {
    "Cairo": "القاهرة",
    "Giza": "الجيزة",
    "Alexandria": "الإسكندرية",
    "North Coast": "الساحل الشمالي",
    "Red Sea": "البحر الأحمر",
    "Suez": "السويس",
    "Qalyubia": "القليوبية",
    "Al Daqahlya": "الدقهلية",
    "South Sainai": "جنوب سيناء",
    "Demyat": "دمياط",
    "Al Menofeya": "المنوفية",
    "Sharqia": "الشرقية",
    "Asyut": "أسيوط",
    "Matrouh": "مطروح",
    "Al Fayum": "الفيوم",
    "El Esmailia": "الإسماعيلية",
    "Al Gharbeya": "الغربية",
    "Al Menya": "المنيا",
    # 10 additional governorates not present in Kaggle CSV (geographically grounded fallback)
    "Port Said": "بورسعيد",
    "Beheira": "البحيرة",
    "Kafr El Sheikh": "كفر الشيخ",
    "Beni Suef": "بني سويف",
    "Sohag": "سوهاج",
    "Qena": "قنا",
    "Luxor": "الأقصر",
    "Aswan": "أسوان",
    "New Valley": "الوادي الجديد",
    "North Sinai": "شمال سيناء",
}

# Fallback governorates & major cities with real coordinates (lat, lon)
EXTRA_GOVERNORATES = {
    "Al Menya": [
        ("Al Menya City", 28.0871, 30.7618),
        ("New Minya City", 28.1110, 30.8080),
        ("Mallawi", 27.7314, 30.8416),
        ("Samalut", 28.3121, 30.7101),
    ],
    "Port Said": [
        ("Port Said City", 31.2653, 32.3019),
        ("Port Fouad", 31.2469, 32.3183),
        ("Al Sharq District", 31.2660, 32.3075),
        ("Al Zohour District", 31.2580, 32.2750),
    ],
    "Beheira": [
        ("Damanhour", 31.0341, 30.4682),
        ("Kafr El Dawwar", 31.1338, 30.1297),
        ("Rashid (Rosetta)", 31.4044, 30.4164),
        ("Wadi El Natrun", 30.3820, 30.3540),
    ],
    "Kafr El Sheikh": [
        ("Kafr El Sheikh City", 31.1107, 30.9388),
        ("Desouk", 31.1326, 30.6479),
        ("Baltim", 31.5535, 31.0928),
        ("El Hamoul", 31.3115, 31.1477),
    ],
    "Beni Suef": [
        ("Beni Suef City", 29.0661, 31.0994),
        ("New Beni Suef City", 29.0480, 31.1320),
        ("El Wasta", 29.3378, 31.2056),
        ("Biba", 28.9225, 30.9850),
    ],
    "Sohag": [
        ("Sohag City", 26.5570, 31.6948),
        ("New Sohag City", 26.4450, 31.6650),
        ("Akhmim", 26.5642, 31.7450),
        ("Girga", 26.3383, 31.8916),
    ],
    "Qena": [
        ("Qena City", 26.1551, 32.7160),
        ("New Qena City", 26.2080, 32.7550),
        ("Nag Hammadi", 26.0495, 32.2414),
        ("Qus", 25.9141, 32.7636),
    ],
    "Luxor": [
        ("Luxor City", 25.6872, 32.6396),
        ("New Thebes City (Tiba)", 25.7360, 32.7520),
        ("Esna", 25.2934, 32.5540),
        ("Armant", 25.6222, 32.5430),
    ],
    "Aswan": [
        ("Aswan City", 24.0889, 32.8998),
        ("New Aswan City", 24.1780, 32.8660),
        ("Kom Ombo", 24.4760, 32.9460),
        ("Edfu", 24.9781, 32.8732),
    ],
    "New Valley": [
        ("Kharga", 25.4390, 30.5586),
        ("Dakhla (Mut)", 25.4950, 28.9800),
        ("Farafra", 27.0568, 27.9703),
    ],
    "North Sinai": [
        ("El Arish", 31.1321, 33.8033),
        ("Bir El Abd", 31.0180, 33.0110),
        ("Sheikh Zuweid", 31.2119, 34.1106),
    ],
}

FEATURE_COLS = [
    "property_type",
    "market_sector",
    "region",
    "city",
    "district",
    "compound",
    "size",
    "bedrooms",
    "bathrooms",
    "latitude",
    "longitude",
    "distance_to_center_km",
    "amenity_rank",
    "is_furnished",
    "is_compound",
    "rooms_total",
    "size_per_room",
    "bath_bed_ratio",
] + [f"am_{k}" for k in TOP_AMENITY_KEYS]

LOW_CARD_CATS = ["property_type", "market_sector", "region"]
HIGH_CARD_CATS = ["city", "district", "compound"]
NUM_COLS = [c for c in FEATURE_COLS if c not in LOW_CARD_CATS + HIGH_CARD_CATS]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.asin(math.sqrt(a)), 2)


def parse_amenities(val) -> set:
    if pd.isna(val) or not val:
        return set()
    try:
        items = ast.literal_eval(str(val))
        return set(items) if isinstance(items, (list, tuple, set)) else set()
    except Exception:
        return set()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["district"] = out["district"].fillna("Other").astype(str).str.strip().replace("", "Other")
    out["compound"] = out["compound"].fillna("Standalone").astype(str).str.strip().replace("", "Standalone")
    out["market_sector"] = out["market_sector"].fillna("Residential").astype(str)
    out["property_type"] = out["property_type"].fillna("Apartment").astype(str)
    out["region"] = out["region"].fillna("Cairo").astype(str)
    out["city"] = out["city"].fillna("Other").astype(str)

    # Furnished indicator extracted from listing title
    titles = out["title"].fillna("").astype(str).str.lower()
    out["is_furnished"] = titles.str.contains(
        r"\bfurnished\b|مفروش|فرش|fully furnished", regex=True
    ).astype(int)

    out["is_compound"] = (out["compound"] != "Standalone").astype(int)
    out["rooms_total"] = out["bedrooms"].fillna(0) + out["bathrooms"].fillna(0)
    out["size_per_room"] = out["size"] / (out["bedrooms"].fillna(0) + 1.0)
    out["bath_bed_ratio"] = out["bathrooms"].fillna(0) / (out["bedrooms"].fillna(0) + 1.0)

    parsed = out["amenities"].apply(parse_amenities)
    for k in TOP_AMENITY_KEYS:
        out[f"am_{k}"] = parsed.apply(lambda s, code=k: 1 if code in s else 0)

    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_pred = np.maximum(y_pred, 1.0)
    mae = float(mean_absolute_error(y_true, y_pred))
    mdae = float(median_absolute_error(y_true, y_pred))
    ape = np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))
    mape = float(np.mean(ape) * 100.0)
    medape = float(np.median(ape) * 100.0)
    within_20 = float(np.mean(ape <= 0.20) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {
        "r2": round(r2, 4),
        "mae": round(mae, 0),
        "mdae": round(mdae, 0),
        "mape_pct": round(mape, 2),
        "medape_pct": round(medape, 2),
        "within_20_pct": round(within_20, 2),
    }


def make_hgb_sqm_pipeline(loss="squared_error", quantile=None, max_iter=600, max_depth=12, lr=0.04):
    pre = ColumnTransformer(
        transformers=[
            (
                "low_cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                LOW_CARD_CATS,
            ),
            (
                "high_cat",
                TargetEncoder(target_type="continuous", smooth="auto", cv=5, random_state=42),
                HIGH_CARD_CATS,
            ),
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ],
        remainder="drop",
    )
    hgb_kwargs = dict(
        loss=loss,
        max_iter=max_iter,
        learning_rate=lr,
        max_depth=max_depth,
        max_leaf_nodes=127 if loss == "squared_error" else 63,
        min_samples_leaf=10 if loss == "squared_error" else 20,
        l2_regularization=0.5 if loss == "squared_error" else 1.0,
        categorical_features=[0, 1, 2],
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=42,
    )
    if quantile is not None:
        hgb_kwargs["quantile"] = quantile

    return Pipeline([("pre", pre), ("reg", HistGradientBoostingRegressor(**hgb_kwargs))])


def predict_from_sqm_model(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return np.exp(model.predict(X)) * X["size"].values


def make_ridge_pipeline():
    pre = ColumnTransformer(
        transformers=[
            ("low_cat", OneHotEncoder(handle_unknown="ignore"), LOW_CARD_CATS),
            ("high_cat", TargetEncoder(target_type="continuous", smooth="auto", cv=5, random_state=42), HIGH_CARD_CATS),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ],
        remainder="drop",
    )
    pipe = Pipeline([("pre", pre), ("reg", Ridge(alpha=10.0))])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def make_rf_pipeline():
    pre = ColumnTransformer(
        transformers=[
            ("low_cat", OneHotEncoder(handle_unknown="ignore"), LOW_CARD_CATS),
            ("high_cat", TargetEncoder(target_type="continuous", smooth="auto", cv=5, random_state=42), HIGH_CARD_CATS),
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ],
        remainder="drop",
    )
    pipe = Pipeline([
        ("pre", pre),
        ("reg", RandomForestRegressor(n_estimators=120, max_depth=20, min_samples_leaf=3, n_jobs=-1, random_state=42)),
    ])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def clean_subset(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, dict]:
    if mode == "sell":
        sub = df[(df["category"].isin(["buy", "commercial_buy"])) & (df["price_period"] == "sell")].copy()
        min_p, max_p = 300_000, 300_000_000
        min_sqm, max_sqm = 5_000, 400_000
    else:
        sub = df[(df["category"].isin(["rent", "commercial_rent"])) & (df["price_period"] == "monthly")].copy()
        min_p, max_p = 2_000, 3_000_000
        min_sqm, max_sqm = 40, 3_500

    before = len(sub)
    sub = sub.dropna(subset=["price", "size", "property_type", "region", "city"])
    sub = sub[
        (sub["price"].between(min_p, max_p))
        & (sub["size"].between(10, 5000))
        & (sub["value_per_sqm"].between(min_sqm, max_sqm))
    ].copy()
    stats = {"rows_before_cleaning": int(before), "rows_after_cleaning": int(len(sub)), "rows_dropped": int(before - len(sub))}
    return sub, stats


def train_mode(df: pd.DataFrame, mode: str, legacy_model=None) -> tuple[dict, dict]:
    print(f"\n==================== TRAINING MODE: {mode.upper()} ====================")
    sub, clean_stats = clean_subset(df, mode)
    sub = engineer_features(sub)

    X = sub[FEATURE_COLS]
    y = sub["price"].values

    # Strict 70 / 15 / 15 split BEFORE any fitting
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, random_state=42
    )
    print(f"Split sizes -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    benchmarks = {}

    # 1. Naive Median Baseline
    med_pred = np.full_like(y_val, np.median(y_train))
    benchmarks["Naive Median"] = compute_metrics(y_val, med_pred)

    # 2. Fair Legacy 8-feature RF (trained strictly on X_train — no data leakage)
    legacy_cols = [
        "property_type", "region", "city", "size", "bedrooms", "bathrooms",
        "distance_to_center_km", "amenity_rank",
    ]
    t0 = time.time()
    legacy_rf = Pipeline([
        ("pre", ColumnTransformer([("txt", OneHotEncoder(handle_unknown="ignore"), ["property_type", "region", "city"])], remainder="passthrough")),
        ("rf", RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)),
    ])
    legacy_rf.fit(X_train[legacy_cols], y_train)
    benchmarks["Legacy 8-feat RF (raw price)"] = {
        **compute_metrics(y_val, legacy_rf.predict(X_val[legacy_cols])),
        "fit_sec": round(time.time() - t0, 2),
    }

    # 3. Ridge Baseline (log-price + new features)
    t0 = time.time()
    ridge = make_ridge_pipeline()
    ridge.fit(X_train, y_train)
    benchmarks["Ridge (log-price)"] = {**compute_metrics(y_val, ridge.predict(X_val)), "fit_sec": round(time.time() - t0, 2)}

    # 4. RandomForest v2 (log-price + new features)
    t0 = time.time()
    rf = make_rf_pipeline()
    rf.fit(X_train, y_train)
    benchmarks["RandomForest v2 (log-price)"] = {**compute_metrics(y_val, rf.predict(X_val)), "fit_sec": round(time.time() - t0, 2)}

    # 5. HistGradientBoostingRegressor predicting log(price/sqm) * size
    t0 = time.time()
    y_train_sqm = np.log(y_train / X_train["size"].values)
    hgb = make_hgb_sqm_pipeline(loss="squared_error", max_iter=600, max_depth=12, lr=0.04)
    hgb.fit(X_train, y_train_sqm)
    benchmarks["HGB v2 (log price/sqm)"] = {
        **compute_metrics(y_val, predict_from_sqm_model(hgb, X_val)),
        "fit_sec": round(time.time() - t0, 2),
    }

    for name, m in benchmarks.items():
        print(f"  {name:34s} | R2={m['r2']:.4f} | MdAE={m['mdae']:,.0f} | MAPE={m['mape_pct']:.1f}% | MedAPE={m['medape_pct']:.1f}% | <=20%={m['within_20_pct']:.1f}%")

    # Retrain winning model (HGB log price/sqm) + P15/P85 quantile models on Train+Val, evaluate on untouched Test
    y_tv_sqm = np.log(y_train_val / X_train_val["size"].values)
    final_point = make_hgb_sqm_pipeline(loss="squared_error", max_iter=600, max_depth=12, lr=0.04)
    final_point.fit(X_train_val, y_tv_sqm)
    test_pred = predict_from_sqm_model(final_point, X_test)
    test_metrics = compute_metrics(y_test, test_pred)

    final_low = make_hgb_sqm_pipeline(loss="quantile", quantile=0.15, max_iter=350, max_depth=8, lr=0.05)
    final_low.fit(X_train_val, y_tv_sqm)

    final_high = make_hgb_sqm_pipeline(loss="quantile", quantile=0.85, max_iter=350, max_depth=8, lr=0.05)
    final_high.fit(X_train_val, y_tv_sqm)

    lo_test = predict_from_sqm_model(final_low, X_test)
    hi_test = predict_from_sqm_model(final_high, X_test)
    coverage = float(np.mean((y_test >= lo_test) & (y_test <= hi_test)) * 100.0)
    test_metrics["interval_coverage_pct"] = round(coverage, 1)

    print(
        f"  FINAL TEST ({mode:4s})               | R2={test_metrics['r2']:.4f} | MdAE={test_metrics['mdae']:,.0f} "
        f"| MAPE={test_metrics['mape_pct']:.1f}% | MedAPE={test_metrics['medape_pct']:.1f}% | <=20%={test_metrics['within_20_pct']:.1f}% | P15-P85 cov={coverage:.1f}%"
    )

    bundle = {
        "point": final_point,
        "low": final_low,
        "high": final_high,
        "target_mode": "log_price_per_sqm",
        "test_metrics": test_metrics,
    }
    report = {
        "cleaning": clean_stats,
        "val_benchmarks": benchmarks,
        "test_metrics": test_metrics,
    }
    return bundle, report


def build_options(df: pd.DataFrame, report: dict) -> dict:
    # Use clean rows from both sell & rent so hierarchy is comprehensive
    sell_df, _ = clean_subset(df, "sell")
    rent_df, _ = clean_subset(df, "rent")
    clean = pd.concat([sell_df, rent_df], ignore_index=True)
    clean["district"] = clean["district"].fillna("Other").astype(str).str.strip().replace("", "Other")
    clean["compound"] = clean["compound"].fillna("Standalone").astype(str).str.strip().replace("", "Standalone")

    # Property types grouped by market sector
    sector_types = {}
    for sector, g in clean.groupby("market_sector"):
        counts = g["property_type"].value_counts()
        sector_types[sector] = counts.index.tolist()

    all_property_types = clean["property_type"].value_counts().index.tolist()
    property_type_sector = (
        clean.groupby("property_type")["market_sector"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )

    # Hierarchical locations: region -> cities -> districts -> compounds + coordinates
    regions_data = {}
    region_counts = clean["region"].value_counts().to_dict()

    for reg, rg in clean.groupby("region"):
        cities_dict = {}
        for city, cg in rg.groupby("city"):
            lat = round(float(cg["latitude"].median()), 5)
            lon = round(float(cg["longitude"].median()), 5)
            dist_km = round(float(cg["distance_to_center_km"].median()), 2)

            districts_dict = {}
            for dist_name, dg in cg.groupby("district"):
                comps = dg["compound"].value_counts().index.tolist()
                if "Standalone" not in comps:
                    comps.append("Standalone")
                districts_dict[dist_name] = {
                    "lat": round(float(dg["latitude"].median()), 5),
                    "lon": round(float(dg["longitude"].median()), 5),
                    "distance_km": round(float(dg["distance_to_center_km"].median()), 2),
                    "compounds": comps[:60],
                }
            # Sort districts by listing count descending
            dist_order = cg["district"].value_counts().index.tolist()
            ordered_districts = {d: districts_dict[d] for d in dist_order if d in districts_dict}

            cities_dict[city] = {
                "lat": lat,
                "lon": lon,
                "distance_km": dist_km,
                "count": int(len(cg)),
                "districts": ordered_districts,
            }
        # Sort cities by listing count descending
        city_order = rg["city"].value_counts().index.tolist()
        regions_data[reg] = {
            "ar": REGION_AR_MAP.get(reg, reg),
            "in_dataset": True,
            "count": int(region_counts.get(reg, 0)),
            "cities": {c: cities_dict[c] for c in city_order if c in cities_dict},
        }

    # Add the remaining 10 official Egyptian governorates with real geo coordinates
    for reg, city_list in EXTRA_GOVERNORATES.items():
        if reg in regions_data:
            continue
        cities_dict = {}
        for cname, lat, lon in city_list:
            dkm = haversine_km(lat, lon, CAIRO_CENTER[0], CAIRO_CENTER[1])
            cities_dict[cname] = {
                "lat": lat,
                "lon": lon,
                "distance_km": dkm,
                "count": 0,
                "districts": {
                    "Other": {
                        "lat": lat,
                        "lon": lon,
                        "distance_km": dkm,
                        "compounds": ["Standalone"],
                    }
                },
            }
        regions_data[reg] = {
            "ar": REGION_AR_MAP.get(reg, reg),
            "in_dataset": False,
            "count": 0,
            "cities": cities_dict,
        }

    # Order regions: Cairo, Giza, Alexandria, North Coast, Red Sea, then others by count, then fallback governorates alphabetically
    ordered_region_names = sorted(
        regions_data.keys(),
        key=lambda r: (-regions_data[r]["count"], r),
    )

    return {
        "feature_cols": FEATURE_COLS,
        "top_amenity_keys": TOP_AMENITY_KEYS,
        "amenities": {k: AMENITY_CODES[k] for k in TOP_AMENITY_KEYS},
        "property_types": all_property_types,
        "sector_types": sector_types,
        "property_type_sector": property_type_sector,
        "region_order": ordered_region_names,
        "regions": regions_data,
        "metrics": {
            "sell": report["sell"]["test_metrics"],
            "rent": report["rent"]["test_metrics"],
        },
    }


def main():
    df = pd.read_csv(DATA_PATH)
    legacy_model = joblib.load(LEGACY_MODEL_PATH) if LEGACY_MODEL_PATH.exists() else None

    sell_bundle, sell_report = train_mode(df, "sell", legacy_model=legacy_model)
    rent_bundle, rent_report = train_mode(df, "rent")

    full_report = {"sell": sell_report, "rent": rent_report}
    model_artifact = {
        "sell": sell_bundle,
        "rent": rent_bundle,
        "feature_cols": FEATURE_COLS,
        "top_amenity_keys": TOP_AMENITY_KEYS,
    }

    joblib.dump(model_artifact, MODEL_OUT_PATH, compress=3)
    options = build_options(df, full_report)
    OPTIONS_OUT_PATH.write_text(json.dumps(options, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_OUT_PATH.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")

    size_mb = MODEL_OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"\nSaved {MODEL_OUT_PATH.name} ({size_mb:.2f} MB), {OPTIONS_OUT_PATH.name}, {REPORT_OUT_PATH.name}")
    print(f"Total governorates/regions covered: {len(options['region_order'])}")


if __name__ == "__main__":
    main()
