# Time Series Forecasting with GluonTS (Full Pipeline)

This repository demonstrates an **end-to-end forecasting platform** using [GluonTS](https://github.com/awslabs/gluonts) with multiple model families (DeepAR, Transformer, Prophet baseline), aligned with production practices for retail/e‑commerce workloads.

## 🚀 What’s Inside
- **Data**: Synthetic multi‑item retail sales (`data/retail_sales_sample.csv`)
- **Training**: `src/train.py` trains/evaluates DeepAR, Transformer, and optional Prophet baseline
- **Serving**: `api/main.py` exposes a **FastAPI** endpoint for predictions using a saved GluonTS predictor
- **Notebook**: `notebooks/forecasting_demo.ipynb` walks through EDA, training, and forecasting visuals
- **Container**: `Dockerfile` for API deployment

## 🛠 Tech
Python • GluonTS (Torch backend) • PyTorch • Prophet • Pandas/Numpy • Matplotlib • FastAPI • Uvicorn • Docker

## 📦 Setup
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## ▶️ Train (choose model)
```bash
python src/train.py --model deepar --epochs 3
python src/train.py --model transformer --epochs 3
# Optional (requires `prophet`):
python src/train.py --model prophet
```

This will create artifacts under `artifacts/<model_name>/`.

## 🌐 Serve API
```bash
uvicorn api.main:app --reload
```
POST to `/forecast` with:
```json
{
  "start": "2022-09-01",
  "horizon": 30,
  "item_id": "item_1"
}
```

## 🧪 Notebook
Open `notebooks/forecasting_demo.ipynb` and run end‑to‑end experiments and plots.

## 🙌 Credits
- Built on top of **GluonTS** by AWS Labs
- Extended by **Bhanu Teja Giddaluru** for portfolio and interview demos
