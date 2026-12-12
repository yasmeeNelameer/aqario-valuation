"""
Aqario (عقاريو) Property Photo Vision Analyzer.

Uses Gemini Vision REST API (via standard `requests` — zero extra heavy SDKs)
to inspect 1-3 property photos and extract:
- finishing_level (core_and_shell / semi_finished / standard / super_lux / ultra_lux)
- finishing_multiplier (calibrated market adjustment: 0.85x to 1.14x)
- is_furnished (bool)
- detected_amenities (subset of Aqario's 16 standardized amenity codes)
- detected_property_type (optional hint)
- concise Arabic & English condition summaries
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

import requests

VALID_AMENITY_CODES = [
    "AC", "BA", "CP", "SE", "SP", "PP", "PG", "SY",
    "BK", "BW", "MR", "VW", "BL", "LB", "CO", "AN",
]

FINISHING_LEVELS: dict[str, dict[str, Any]] = {
    "core_and_shell": {
        "ar": "طوب أحمر / على المحارة",
        "en": "Core & Shell (Unfinished)",
        "multiplier": 0.85,
        "delta_label": "-15%",
    },
    "semi_finished": {
        "ar": "نصف تشطيب",
        "en": "Semi-Finished",
        "multiplier": 0.92,
        "delta_label": "-8%",
    },
    "standard": {
        "ar": "تشطيب لوكس / قياسي",
        "en": "Standard / Lux",
        "multiplier": 1.00,
        "delta_label": "0%",
    },
    "super_lux": {
        "ar": "تشطيب سوبر لوكس",
        "en": "Super Lux",
        "multiplier": 1.06,
        "delta_label": "+6%",
    },
    "ultra_lux": {
        "ar": "تشطيب ألترا لوكس / فندقي",
        "en": "Ultra Lux / Designer",
        "multiplier": 1.14,
        "delta_label": "+14%",
    },
}

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-latest",
    "gemini-3-flash-preview",
]

ANALYSIS_PROMPT = """You are a senior Egyptian real-estate appraiser for Aqario (عقاريو).
Inspect the uploaded property photo(s) carefully and return ONLY a valid JSON object matching this exact schema:
{
  "is_property_photo": true or false,
  "finishing_level": one of ["core_and_shell", "semi_finished", "standard", "super_lux", "ultra_lux"],
  "finishing_score": integer 1 to 10,
  "is_furnished": true or false,
  "detected_property_type": one of ["Apartment", "Villa", "Chalet", "Duplex", "Penthouse", "Townhouse", "Office Space", "Shop", "Clinic", "Unknown"],
  "detected_amenities": array of codes ONLY from ["AC", "BA", "CP", "SE", "SP", "PP", "PG", "SY", "BK", "BW", "MR", "VW", "BL", "LB", "CO"],
  "summary_ar": "جملة أو جملتين احترافيتين بالعربي تصف حالة التشطيب والفرش والملاحظات البصرية في الصورة",
  "summary_en": "1-2 concise professional sentences in English describing finishing quality, furniture, and visual highlights",
  "highlights_ar": ["ملاحظة قصيرة 1", "ملاحظة قصيرة 2", "ملاحظة قصيرة 3"],
  "highlights_en": ["Short highlight 1", "Short highlight 2", "Short highlight 3"]
}

Amenity code meanings:
- AC: visible A/C unit or central A/C vents
- BA: balcony or terrace
- CP: covered parking / garage
- SE: gated compound / security desk / CCTV
- SP: shared swimming pool
- PP: private swimming pool
- PG: private garden / yard
- SY: gym / fitness area
- BK: kitchen appliances (oven, fridge, built-in stove, hood)
- BW: built-in wardrobes / closets
- MR: maid's room
- VW: view of sea, pool, lake, or Nile water
- BL: open landmark / landscape / panoramic view
- LB: hotel-style lobby / marble building entrance
- CO: concierge / reception desk

Be realistic and conservative: only include amenities you actually see or strongly infer from the photo(s).
If the photo does NOT show a property/building/interior/exterior real estate scene, set "is_property_photo": false.
"""


def get_api_key(explicit_key: str | None = None) -> str:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


def _detect_mime(filename: str, raw_bytes: bytes) -> str:
    lower = (filename or "").lower()
    if lower.endswith(".png") or raw_bytes.startswith(b"\x89PNG"):
        return "image/png"
    if lower.endswith(".webp") or raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _normalize_result(parsed: dict[str, Any]) -> dict[str, Any]:
    level = str(parsed.get("finishing_level", "standard")).strip().lower()
    if level not in FINISHING_LEVELS:
        level = "standard"

    meta = FINISHING_LEVELS[level]
    raw_am = parsed.get("detected_amenities") or []
    clean_am = [c for c in raw_am if c in VALID_AMENITY_CODES]

    score = parsed.get("finishing_score", 6)
    try:
        score = max(1, min(10, int(score)))
    except Exception:
        score = 6

    return {
        "is_property_photo": bool(parsed.get("is_property_photo", True)),
        "finishing_level": level,
        "finishing_label_ar": meta["ar"],
        "finishing_label_en": meta["en"],
        "finishing_score": score,
        "finishing_multiplier": float(meta["multiplier"]),
        "finishing_delta_label": meta["delta_label"],
        "is_furnished": bool(parsed.get("is_furnished", False)),
        "detected_property_type": str(parsed.get("detected_property_type", "Unknown")),
        "detected_amenities": sorted(set(clean_am)),
        "summary_ar": str(parsed.get("summary_ar", "")).strip(),
        "summary_en": str(parsed.get("summary_en", "")).strip(),
        "highlights_ar": [str(x) for x in (parsed.get("highlights_ar") or [])[:4]],
        "highlights_en": [str(x) for x in (parsed.get("highlights_en") or [])[:4]],
    }


def analyze_property_images(
    images: list[tuple[str, bytes]],
    api_key: str | None = None,
    timeout: int = 35,
) -> dict[str, Any]:
    """Analyze 1-3 property images with Gemini Vision and return structured attributes."""
    key = get_api_key(api_key)
    if not key:
        raise ValueError("MISSING_API_KEY")

    if not images:
        raise ValueError("NO_IMAGES")

    parts: list[dict[str, Any]] = [{"text": ANALYSIS_PROMPT}]
    for fname, raw_bytes in images[:3]:
        mime = _detect_mime(fname, raw_bytes)
        parts.append(
            {
                "inline_data": {
                    "mime_type": mime,
                    "data": base64.b64encode(raw_bytes).decode("ascii"),
                }
            }
        )

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.15,
            "responseMimeType": "application/json",
        },
    }

    last_err = ""
    for model_name in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last_err = f"Network error: {exc}"
            continue

        if resp.status_code == 200:
            body = resp.json()
            candidates = body.get("candidates") or []
            if not candidates:
                last_err = "Empty model response"
                continue
            resp_parts = candidates[0].get("content", {}).get("parts") or []
            text_parts = [p.get("text", "") for p in resp_parts if p.get("text") and not p.get("thought")]
            text = (text_parts[-1] if text_parts else "").strip()
            if text.startswith("```"):
                text = text.strip("`").lstrip("json").strip()
            parsed = json.loads(text)
            result = _normalize_result(parsed)
            result["vision_model"] = model_name
            return result

        # If model not found (404), try fallback model; for auth/quota errors fail fast
        err_msg = resp.text[:300]
        last_err = f"HTTP {resp.status_code}: {err_msg}"
        if resp.status_code in (400, 401, 403):
            raise RuntimeError(f"INVALID_API_KEY: {last_err}")
        if resp.status_code == 429:
            raise RuntimeError(f"QUOTA_EXCEEDED: {last_err}")

    raise RuntimeError(f"VISION_FAILED: {last_err}")
