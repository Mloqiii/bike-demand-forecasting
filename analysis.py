"""Forecast daily bike rentals and build an interactive dashboard."""
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error

DATA_URL = ("https://raw.githubusercontent.com/christophM/interpretable-ml-book/"
            "master/data/bike.csv")
TEST_DAYS = 120


def load(source=DATA_URL) -> pd.DataFrame:
    df = pd.read_csv(source, parse_dates=["dteday"])
    return df.sort_values("dteday").reset_index(drop=True)


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[["temp", "hum", "windspeed"]].copy()
    X["weekday"] = df["dteday"].dt.dayofweek
    X["month"] = df["dteday"].dt.month
    X["workday"] = (df["workday"] == "Y").astype(int)
    X["weather"] = df["weather"].astype("category").cat.codes
    X["trend"] = (df["dteday"] - df["dteday"].min()).dt.days
    # Only values known two or more days earlier, so nothing leaks from the future
    X["lag_2"] = df["cnt"].shift(2)
    X["lag_7"] = df["cnt"].shift(7)
    X["mean_14"] = df["cnt"].shift(2).rolling(14).mean()
    return X


def run(df: pd.DataFrame) -> dict:
    X = features(df).iloc[20:]
    y = df["cnt"].iloc[20:]
    dates = df["dteday"].iloc[20:]
    # Time-ordered split: train on the past, test on the most recent days
    X_train, X_test = X.iloc[:-TEST_DAYS], X.iloc[-TEST_DAYS:]
    y_train, y_test = y.iloc[:-TEST_DAYS], y.iloc[-TEST_DAYS:]

    predictions = {"Same day last week (baseline)": X_test["lag_7"].to_numpy()}
    for name, model in {
        "Random forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=3, random_state=42),
        "Gradient boosting": HistGradientBoostingRegressor(
            learning_rate=0.03, max_iter=300, random_state=42),
    }.items():
        predictions[name] = model.fit(X_train, y_train).predict(X_test)

    models = [{"name": n, "mae": round(float(mean_absolute_error(y_test, p)))}
              for n, p in predictions.items()]
    return {
        "days": len(df),
        "average": round(float(df["cnt"].mean())),
        "models": models,
        "dates": [d.strftime("%Y-%m-%d") for d in dates.iloc[-TEST_DAYS:]],
        "actual": [int(v) for v in y_test],
        "predictions": {n: [round(float(v)) for v in p] for n, p in predictions.items()},
    }


def main() -> None:
    results = run(load())
    template = Path("dashboard.html").read_text(encoding="utf-8")
    Path("site").mkdir(exist_ok=True)
    Path("site/index.html").write_text(
        template.replace("__DATA__", json.dumps(results)), encoding="utf-8")
    print(results["models"])


if __name__ == "__main__":
    main()
