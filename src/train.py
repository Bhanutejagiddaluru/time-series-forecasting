import argparse, os, json, pandas as pd, numpy as np
from pathlib import Path

ARTIFACT_DIR = Path("artifacts")

def ensure_dirs(model_name: str):
    path = ARTIFACT_DIR / model_name
    path.mkdir(parents=True, exist_ok=True)
    return path

def load_data(csv_path="data/retail_sales_sample.csv", train_ratio=0.9):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    # pivot into GluonTS friendly grouped series
    series = {}
    for k, g in df.groupby("item_id"):
        g = g.sort_values("timestamp")
        series[k] = g[["timestamp","value"]].reset_index(drop=True)
    cutoff = {}
    for k, g in series.items():
        n = len(g)
        split = int(n*train_ratio)
        cutoff[k] = split
    return series, cutoff

def to_gluonts_dataset(series, cutoff, is_train=True, freq="D"):
    # lazy import to avoid heavy deps when not needed
    from gluonts.dataset.common import ListDataset
    ds = []
    for k, g in series.items():
        split = cutoff[k]
        if is_train:
            target = g["value"].iloc[:split].to_numpy(dtype=float)
            start = g["timestamp"].iloc[0]
        else:
            target = g["value"].to_numpy(dtype=float)
            start = g["timestamp"].iloc[0]
        ds.append({"item_id": k, "start": start, "target": target})
    return ListDataset(ds, freq=freq)

def evaluate(gluonts_predictor, test_ds, horizon=30):
    from gluonts.evaluation import Evaluator
    from gluonts.evaluation.backtest import make_evaluation_predictions
    forecast_it, ts_it = make_evaluation_predictions(dataset=test_ds, predictor=gluonts_predictor, num_samples=100)
    forecasts = list(forecast_it)
    tss = list(ts_it)
    evaluator = Evaluator(quantiles=(0.1,0.5,0.9))
    agg_metrics, item_metrics = evaluator(iter(tss), iter(forecasts))
    return agg_metrics

def train_deepar(series, cutoff, epochs=5, lr=1e-3, horizon=30, freq="D"):
    from gluonts.torch.model.deepar import DeepAREstimator
    from gluonts.torch.distributions import StudentTOutput
    from gluonts.dataset.common import ListDataset
    from gluonts.torch import Trainer

    train_ds = to_gluonts_dataset(series, cutoff, is_train=True, freq=freq)
    estimator = DeepAREstimator(
        prediction_length=horizon,
        context_length=horizon*2,
        freq=freq,
        distr_output=StudentTOutput(),
        trainer=Trainer(epochs=epochs, learning_rate=lr)
    )
    predictor = estimator.train(training_data=train_ds)
    return predictor

def train_transformer(series, cutoff, epochs=5, lr=1e-3, horizon=30, freq="D"):
    from gluonts.torch.model.transformer import TransformerEstimator
    from gluonts.torch import Trainer
    train_ds = to_gluonts_dataset(series, cutoff, is_train=True, freq=freq)
    estimator = TransformerEstimator(
        prediction_length=horizon,
        context_length=horizon*2,
        freq=freq,
        model_dim=32,
        num_heads=4,
        trainer=Trainer(epochs=epochs, learning_rate=lr)
    )
    predictor = estimator.train(training_data=train_ds)
    return predictor

def train_prophet(series, cutoff, horizon=30):
    # Baseline per-item Prophet; returns simple JSON forecasts for one item
    try:
        from prophet import Prophet
    except Exception as e:
        raise RuntimeError("Prophet not installed. Remove --model prophet or install extras.") from e
    forecasts = {}
    for k, g in series.items():
        split = cutoff[k]
        train = g.iloc[:split].rename(columns={"timestamp":"ds","value":"y"})
        m = Prophet(weekly_seasonality=True, daily_seasonality=False)
        m.fit(train)
        future = m.make_future_dataframe(periods=horizon, freq="D")
        fcst = m.predict(future)[["ds","yhat"]].tail(horizon)
        forecasts[k] = fcst.to_dict(orient="records")
    return forecasts

def save_gluonts_predictor(predictor, path):
    predictor.serialize(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["deepar","transformer","prophet"], required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--freq", type=str, default="D")
    p.add_argument("--data", type=str, default="data/retail_sales_sample.csv")
    args = p.parse_args()

    series, cutoff = load_data(args.data)

    if args.model == "prophet":
        out_dir = ensure_dirs("prophet")
        forecasts = train_prophet(series, cutoff, horizon=args.horizon)
        with open(out_dir / "prophet_forecasts.json","w") as f:
            json.dump(forecasts, f, indent=2, default=str)
        print("Saved Prophet forecasts to", out_dir / "prophet_forecasts.json")
        return

    if args.model == "deepar":
        predictor = train_deepar(series, cutoff, epochs=args.epochs, horizon=args.horizon, freq=args.freq)
        out_dir = ensure_dirs("deepar")
    else:
        predictor = train_transformer(series, cutoff, epochs=args.epochs, horizon=args.horizon, freq=args.freq)
        out_dir = ensure_dirs("transformer")

    # Save predictor and metrics
    from gluonts.dataset.common import ListDataset
    test_ds = to_gluonts_dataset(series, cutoff, is_train=False, freq=args.freq)
    metrics = evaluate(predictor, test_ds, horizon=args.horizon)
    with open(out_dir / "metrics.json","w") as f:
        json.dump(metrics, f, indent=2)

    save_gluonts_predictor(predictor, out_dir)
    print(f"Saved predictor to {out_dir} and metrics.json")

if __name__ == "__main__":
    main()
