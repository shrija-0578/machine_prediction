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


@app.post("/api/predict")
async def predict_health(
    file: UploadFile = File(...),
    age: int = Form(10),
    machine_model: str = Form("model3"),
):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    df.columns = [c.strip() for c in df.columns]
    missing_sensors = [s for s in SENSORS if s not in df.columns]
    if missing_sensors:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required sensor columns: {', '.join(missing_sensors)}",
        )

    if len(df) < 3:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least 3 hourly rows (24 rows recommended for full rolling window).",
        )

    # Sort chronologically if datetime column exists
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df = df.sort_values("datetime").reset_index(drop=True)
        timestamps = df["datetime"].dt.strftime("%Y-%m-%d %H:%M").fillna("").tolist()
    else:
        timestamps = [f"Hour {i + 1}" for i in range(len(df))]

    # Keep the latest 24 hours if a longer log is uploaded
    if len(df) > 24:
        df = df.tail(24).reset_index(drop=True)
        timestamps = timestamps[-24:]

    machine_id = int(df["machineID"].iloc[-1]) if "machineID" in df.columns else 1
    used_age = int(df["age"].iloc[-1]) if "age" in df.columns and pd.notna(df["age"].iloc[-1]) else int(age)

    if "model" in df.columns and pd.notna(df["model"].iloc[-1]):
        raw_mod = str(df["model"].iloc[-1]).strip().lower()
        used_model_label = raw_mod if raw_mod in MODEL_CODE_MAP else f"model{raw_mod}" if f"model{raw_mod}" in MODEL_CODE_MAP else "model3"
    else:
        used_model_label = machine_model.strip().lower()

    model_code = MODEL_CODE_MAP.get(used_model_label, 2)

    work = df.copy()
    work["age"] = used_age
    work["model"] = model_code

    # Replicate exact 24h rolling feature engineering from training pipeline
    for s in SENSORS:
        work[s] = pd.to_numeric(work[s], errors="coerce").ffill().bfill()
        work[f"{s}_mean_3h"] = work[s].rolling(3, min_periods=1).mean()
        work[f"{s}_mean_24h"] = work[s].rolling(24, min_periods=1).mean()
        work[f"{s}_std_24h"] = work[s].rolling(24, min_periods=1).std().fillna(0.0)
        work[f"{s}_dev_24h"] = work[s] - work[f"{s}_mean_24h"]
        work[f"{s}_diff1"] = work[s].diff(1).fillna(0.0)

    X = work[FEATURE_COLS]
    probs = model.predict_proba(X)[:, 1]
    latest_prob = float(probs[-1])

    # Three-tier status classification aligned with tuned 0.90 cutoff
    if latest_prob >= THRESHOLD:
        status = "critical"
        verdict = "CRITICAL PRE-FAILURE WARNING — Inspection Required Within 24h"
    elif latest_prob >= 0.50:
        status = "warning"
        verdict = "ELEVATED DRIFT — Monitor Sensor Stability Closely"
    else:
        status = "normal"
        verdict = "NORMAL — No Breakdown Predicted Within 24h"

    sensor_summary = {}
    for s in SENSORS:
        sensor_summary[s] = {
            "latest": round(float(work[s].iloc[-1]), 2),
            "mean_24h": round(float(work[f"{s}_mean_24h"].iloc[-1]), 2),
            "std_24h": round(float(work[f"{s}_std_24h"].iloc[-1]), 2),
        }

    hourly_log = []
    for i in range(len(work)):
        p = float(probs[i])
        hourly_log.append({
            "timestamp": timestamps[i] or f"Hour {i + 1}",
            "volt": round(float(work["volt"].iloc[i]), 2),
            "rotate": round(float(work["rotate"].iloc[i]), 2),
            "pressure": round(float(work["pressure"].iloc[i]), 2),
            "vibration": round(float(work["vibration"].iloc[i]), 2),
            "risk_pct": round(p * 100, 1),
            "alert": bool(p >= THRESHOLD),
        })

    return {
        "machine_id": machine_id,
        "age": used_age,
        "model": used_model_label,
        "rows_analyzed": len(work),
        "threshold_pct": round(THRESHOLD * 100, 1),
        "latest_risk_pct": round(latest_prob * 100, 1),
        "status": status,
        "verdict": verdict,
        "sensors": sensor_summary,
        "hourly_log": hourly_log,
    }