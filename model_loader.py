"""Helper to load model_v2.joblib either directly or from split chunks in model_parts/."""

import io
from pathlib import Path

import joblib


def load_model_artifact(base_dir: Path) -> dict:
    single_file = base_dir / "model_v2.joblib"
    if single_file.exists():
        return joblib.load(single_file)

    parts_dir = base_dir / "model_parts"
    parts = sorted(parts_dir.glob("part_*"))
    if not parts:
        raise FileNotFoundError(f"No model_v2.joblib or model_parts/part_* found in {base_dir}")

    buf = io.BytesIO()
    for part in parts:
        buf.write(part.read_bytes())
    buf.seek(0)
    return joblib.load(buf)
