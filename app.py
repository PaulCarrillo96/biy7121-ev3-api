import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

MODEL_PATH = "modelo_entrenado.pkl"
REQUIRED_FEATURES = ["Año", "Dias_Preemergencia", "Consumo_Electrico_GWh"]

# ✅ Cargar modelo con joblib (recomendado para sklearn)
model = joblib.load(MODEL_PATH)

app = FastAPI(title="API - Árbol de Decisión (Región)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    rows: list[dict]

@app.get("/")
def home():
    return {"status": "ok", "message": "API lista. Usa POST /predict"}

@app.post("/predict")
def predict(req: PredictRequest):
    df = pd.DataFrame(req.rows)

    missing = [c for c in REQUIRED_FEATURES if c not in df.columns]
    if missing:
        return {
            "error": "Faltan columnas obligatorias",
            "missing_columns": missing,
            "received_columns": list(df.columns)
        }

    X = df[REQUIRED_FEATURES]
    preds = model.predict(X)

    return {
        "n_rows": len(X),
        "used_features": REQUIRED_FEATURES,
        "predictions": preds.tolist()
    }
