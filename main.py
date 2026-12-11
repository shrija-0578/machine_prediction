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