import io
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Machine Health Diagnostic API")

# Load saved LightGBM artifact (model + feature names + tuned threshold)
artifact = joblib.load("pdm_early_warning_lgbm.pkl")
model = artifact["model"]
FEATURE_COLS = artifact["feature_cols"]
THRESHOLD = float(artifact["threshold"])

MODEL_CODE_MAP = {"model1": 0, "model2": 1, "model3": 2, "model4": 3}
SENSORS = ["volt", "rotate", "pressure", "vibration"]

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_index():
    return FileResponse("static/index.html")


@app.get("/api/template-csv")
def download_template_csv():
    """Provides a clean 24-hour CSV template with realistic normal baseline values."""
    rng = np.random.default_rng(42)
    hours = pd.date_range("2026-12-01 00:00:00", periods=24, freq="h")
    df = pd.DataFrame({
        "datetime": hours.strftime("%Y-%m-%d %H:%M:%S"),
        "machineID": 91,
        "volt": np.round(rng.normal(170.5, 8.0, 24), 2),
        "rotate": np.round(rng.normal(447.0, 25.0, 24), 2),
        "pressure": np.round(rng.normal(100.5, 6.0, 24), 2),
        "vibration": np.round(rng.normal(40.2, 2.5, 24), 2),
        "age": 12,
        "model": "model3",
    })
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_24h_telemetry.csv"},
    )