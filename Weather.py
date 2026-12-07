import argparse
from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATA_FILE = Path(__file__).with_name("localweather.csv")
PREDICTORS = [
    "precip",
    "temp_max",
    "temp_min",
    "month_day_max",
    "max_min",
    "monthly_avg",
    "day_of_year_avg",
]


def load_weather(path: Path) -> pd.DataFrame:
    weather = pd.read_csv(path, index_col="DATE", parse_dates=["DATE"])
    required = {"PRCP", "TMAX", "TMIN"}
    missing = required.difference(weather.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    if weather.index.has_duplicates:
        raise ValueError("CSV contains multiple weather records for the same date")

    weather = weather[["PRCP", "TMAX", "TMIN"]].sort_index().rename(
        columns={"PRCP": "precip", "TMAX": "temp_max", "TMIN": "temp_min"}
    )
    weather = weather.apply(pd.to_numeric, errors="coerce")
    weather["precip"] = weather["precip"].fillna(0)
    return weather


def make_features(weather: pd.DataFrame) -> pd.DataFrame:
    temp_max = weather["temp_max"]
    temp_min = weather["temp_min"]
    features = weather.copy()

    rolling_max = temp_max.rolling(window=30, min_periods=1).mean()
    features["month_day_max"] = rolling_max / temp_max.where(temp_max.ne(0))
    features["max_min"] = temp_max / temp_min.where(temp_min.ne(0))
    features["monthly_avg"] = temp_max.groupby(temp_max.index.month).transform(
        lambda values: values.expanding().mean()
    )
    features["day_of_year_avg"] = temp_max.groupby(
        temp_max.index.day_of_year
    ).transform(lambda values: values.expanding().mean())
    return features


def make_training_data(
    weather: pd.DataFrame, features: pd.DataFrame
) -> pd.DataFrame:
    next_date = weather.index.to_series().shift(-1)
    tomorrow = weather["temp_max"].shift(-1)
    is_next_calendar_day = next_date.eq(
        weather.index.to_series() + pd.Timedelta(days=1)
    )
    target = tomorrow.where(is_next_calendar_day).rename("target")
    return pd.concat([features, target], axis=1).dropna()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict tomorrow's maximum temperature from local weather history."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_FILE,
        help="Path to a NOAA-style CSV (default: localweather.csv beside this script)",
    )
    args = parser.parse_args()

    weather = load_weather(args.data)
    features = make_features(weather)
    training_data = make_training_data(weather, features)
    split = int(len(training_data) * 0.8)
    if split == 0 or split == len(training_data):
        raise ValueError("Not enough consecutive, complete weather records to train and test.")

    train = training_data.iloc[:split]
    test = training_data.iloc[split:]
    model = Ridge(alpha=0.1)
    model.fit(train[PREDICTORS], train["target"])
    test_predictions = model.predict(test[PREDICTORS])
    mae = mean_absolute_error(test["target"], test_predictions)
    rmse = mean_squared_error(test["target"], test_predictions) ** 0.5

    prediction_rows = features.dropna(subset=PREDICTORS)
    if prediction_rows.empty:
        raise ValueError("No complete weather record is available for a prediction.")
    latest_date = prediction_rows.index[-1]
    model.fit(training_data[PREDICTORS], training_data["target"])
    prediction = model.predict(prediction_rows.loc[[latest_date], PREDICTORS])[0]

    print(f"Chronological holdout ({len(test)} days):")
    print(f"  Mean absolute error: {mae:.1f} F")
    print(f"  Root mean squared error: {rmse:.1f} F")
    print(f"Latest observation: {latest_date:%Y-%m-%d}")
    print(
        f"Predicted high for {(latest_date + pd.Timedelta(days=1)):%Y-%m-%d}: "
        f"{prediction:.1f} F"
    )


if __name__ == "__main__":
    main()
