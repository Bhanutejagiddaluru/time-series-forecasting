from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from pathlib import Path
import pandas as pd

APP = FastAPI(title="Forecasting API")

class ForecastRequest(BaseModel):
    start: str
    horizon: int = 30
    item_id: Optional[str] = "item_1"
    model: str = "deepar"  # deepar or transformer

def load_predictor(model_name: str):
    from gluonts.model.predictor import Predictor
    model_dir = Path("artifacts") / model_name
    if not model_dir.exists():
        raise RuntimeError(f"Model artifacts not found at {model_dir}. Train first.")
    return Predictor.deserialize(model_dir)

@APP.get("/health")
def health():
    return {"status":"ok"}

@APP.post("/forecast")
def forecast(req: ForecastRequest):
    predictor = load_predictor(req.model)
    # load a single series for inference
    df = pd.read_csv("data/retail_sales_sample.csv", parse_dates=["timestamp"])
    g = df[df["item_id"]==req.item_id].sort_values("timestamp")
    start = g["timestamp"].iloc[0]
    target = g["value"].to_numpy().astype(float)

    from gluonts.dataset.common import ListDataset
    ds = ListDataset([{"item_id": req.item_id, "start": start, "target": target}], freq="D")
    forecasts = list(predictor.predict(ds, num_samples=100))
    fc = forecasts[0]
    out = {
        "start": str(fc.start_date),
        "freq": fc.freq,
        "mean": fc.mean.tolist(),
        "p50": fc.quantile(0.5).tolist(),
        "p10": fc.quantile(0.1).tolist(),
        "p90": fc.quantile(0.9).tolist(),
    }
    return out
