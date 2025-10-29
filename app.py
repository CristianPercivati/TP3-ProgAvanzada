from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel, Field
import joblib, json, pandas as pd, uvicorn
import time
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Request
import logging
from pythonjsonlogger import jsonlogger
import os

# Iniciamos el logger
logger = logging.getLogger("wine_api")
logger.setLevel(logging.INFO)

# Si no existe la carpeta log, la creamos
os.makedirs("logs", exist_ok=True)

# Formato JSON para los logs, para esto usamos jsonlogger
# Acá definimos el handler en steam
logHandler = logging.StreamHandler()
# Y usamos el formatter de jsonlogger
formatter = jsonlogger.JsonFormatter(
    fmt="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logHandler.setFormatter(formatter)
# Asignamos el handler
logger.addHandler(logHandler)

# Y el handler por archivo (así se guarda un .log)
file_handler = logging.FileHandler("logs/app.log", encoding="utf-8")
file_formatter = jsonlogger.JsonFormatter(
    fmt="%(asctime)s %(levelname)s %(name)s %(message)s"
)
file_handler.setFormatter(file_formatter)
logger.addHandler(file_handler)

app = FastAPI(title="Clasificación de vinos API", version="1.0.0")

model_version = '1.0.0'
model_accuracy = 0.97

try:
    model = joblib.load("models/wine_model.joblib") # Asegurarse que la ruta es correcta!
    with open("models/wine_columns.json") as f:
        columns = json.load(f)
    logger.info({"event": "model_loaded", "num_columns": len(columns)}) # Si encuentra las columnas, lo registramos
except Exception as e:
    logger.error({"event": "model_load_error", "error": str(e)}) # Si no las encuentra, guardamos en el log el error
    model = None
    columns = None

class WineRecord(BaseModel):
    alcohol: float
    malic_acid: float
    ash: float
    alcalinity_of_ash: float
    magnesium: float
    total_phenols: float
    flavanoids: float
    nonflavanoid_phenols: float
    proanthocyanins: float
    color_intensity: float
    hue: float
    od280_od315_of_diluted_wines: float = Field(..., alias="od280/od315_of_diluted_wines")
    proline: float


class BatchRequest(BaseModel):
    records: list[WineRecord]

# Middleware para medir tiempo de procesamiento y logging
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    # Ahora vamos a tener un header que muestre el tiempo procesadod
    response.headers["X-Process-Time-ms"] = f"{process_time:.2f}"

    # Log estructurado, que muestra el método, url y status de la petición + latencia en ms y hora.
    log_data = {
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "latency_ms": round(process_time, 2),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    logger.info(log_data)
    return response

# Esta función es para tirar warnings si los rangos de los valores que reciben la API son incorrectos, como una validación más.
def check_wine_ranges(df: pd.DataFrame):
    warnings = []
    if not (10 <= df["alcohol"].iloc[0] <= 15):
        warnings.append("Alcohol fuera del rango esperado (10–15)")
    if not (0 <= df["malic_acid"].iloc[0] <= 6):
        warnings.append("Ácido málico fuera de rango (0–6)")
    if not (1 <= df["ash"].iloc[0] <= 4):
        warnings.append("Cenizas fuera de rango (1–4)")
    return warnings

@app.get("/health")
def health():
    logger.info({"event": "health_check"})
    return {"status": "ok", "model_version": model_version, "accuracy": model_accuracy}

@app.post("/predict")
async def predict(record: WineRecord):
    try:
        df = pd.DataFrame([record.dict(by_alias=True)])[columns]
        warnings = check_wine_ranges(df)
        pred = model.predict(df)[0]
        proba = model.predict_proba(df)[0].tolist()

        if warnings:
            logger.warning({
                "event": "input_warning",
                "input": record.dict(),
                "warnings": warnings
            })

        logger.info({
            "event": "prediction_single",
            "input": record.dict(),
            "prediction": int(pred),
            "latency_ms": None
        })

        # Ahora devolvemos warnings, si es que existen
        return {"prediction": int(pred), "probabilities": proba, "warnings": warnings}
    except Exception as e:
        logger.error({"event": "prediction_error", "error": str(e)})
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-batch")
async def predict_batch(batch: BatchRequest):
    try:
        start_pred = time.time()
        df = pd.DataFrame([r.dict(by_alias=True) for r in batch.records])[columns]
        warnings_list = []

        # Recorremos fila por fila para validar rangos
        for i, row in df.iterrows():
            row_df = pd.DataFrame([row])
            w = check_wine_ranges(row_df)
            if w:
                warnings_list.append({"sample": i, "warnings": w})
                logger.warning({
                    "event": "batch_input_warning",
                    "record_index": i,
                    "input": row.to_dict(),
                    "warnings": w
                })

        preds = model.predict(df).tolist()
        probas = model.predict_proba(df).tolist()
        latency_ms = round((time.time() - start_pred) * 1000, 2)

        logger.info({
            "event": "prediction_batch",
            "n_samples": len(df),
            "latency_ms": latency_ms,
            "predictions_preview": preds[:5]  # muestra las primeras 5, por si el batch es muy largo!
        })

        return {
            "n_samples": len(df),
            "predictions": preds,
            "probabilities": probas,
            "warnings": warnings_list
        }

    except Exception as e:
        logger.error({"event": "batch_prediction_error", "error": str(e)})
        raise HTTPException(status_code=500, detail=str(e))

def run():
    uvicorn.run(app, host="0.0.0.0", port=8000)
