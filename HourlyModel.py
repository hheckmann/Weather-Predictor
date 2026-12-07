import math
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from sklearn.linear_model import Ridge


MIN_HOURLY_TRAINING_SAMPLES = 12
MIN_HISTORICAL_HOURLY_ROWS = 30
LOCAL_TIMEZONE = ZoneInfo("America/Los_Angeles")
ONLINE_HOURLY_PREDICTORS = [
    "nws_forecast_temperature",
    "origin_temperature",
    "hour_sin",
    "hour_cos",
]
HISTORICAL_HOURLY_PREDICTORS = [
    "origin_temperature",
    "hour_sin",
    "hour_cos",
]


def initialize_hourly_tables(path: Path) -> None:
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS hourly_observations (
                    hour_start TEXT PRIMARY KEY,
                    temperature_f REAL NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS hourly_forecasts (
                    target_hour TEXT PRIMARY KEY,
                    fetched_at TEXT NOT NULL,
                    nws_forecast_temperature REAL NOT NULL,
                    origin_temperature REAL NOT NULL,
                    hour_sin REAL NOT NULL,
                    hour_cos REAL NOT NULL,
                    historical_prediction REAL,
                    online_prediction REAL
                )
                """
            )
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(hourly_forecasts)"
                )
            }
            if "historical_prediction" not in columns:
                connection.execute(
                    "ALTER TABLE hourly_forecasts "
                    "ADD COLUMN historical_prediction REAL"
                )


def utc_hour_key(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:00:00Z")


def next_hour_forecast(
    periods: list[dict], now_utc: datetime
) -> tuple[datetime, float]:
    current_hour = now_utc.replace(minute=0, second=0, microsecond=0)
    target_hour = current_hour + timedelta(hours=1)
    for period in periods:
        start_time = datetime.fromisoformat(
            period["startTime"].replace("Z", "+00:00")
        )
        if start_time.astimezone(timezone.utc) != target_hour:
            continue
        value = period.get("temperature")
        if value is None:
            break
        unit = period.get("temperatureUnit")
        if unit is None:
            raise ValueError("NWS hourly forecast is missing its temperature unit")
        return target_hour, _to_fahrenheit(value, unit)
    raise ValueError(f"No NWS hourly forecast found for {target_hour.isoformat()}")


def _to_fahrenheit(value: float, unit: str) -> float:
    if unit.lower() in {"f", "degf", "wmounit:degf"}:
        return value
    if unit.lower() in {"c", "degc", "wmounit:degc"}:
        return value * 9 / 5 + 32
    raise ValueError(f"Unsupported temperature unit from weather.gov: {unit}")


def store_hourly_observations(
    path: Path, readings: dict[str, list[float]]
) -> None:
    rows = [
        (hour_start, sum(values) / len(values))
        for hour_start, values in readings.items()
        if values
    ]
    if not rows:
        return
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.executemany(
                """
                INSERT INTO hourly_observations (hour_start, temperature_f)
                VALUES (?, ?)
                ON CONFLICT(hour_start) DO UPDATE SET
                    temperature_f = excluded.temperature_f
                """,
                rows,
            )


def train_historical_hourly_model(
    path: Path, now_utc: datetime
) -> tuple[Ridge, pd.Series, pd.Series, str]:
    current_hour = now_utc.replace(minute=0, second=0, microsecond=0)
    with closing(sqlite3.connect(path)) as connection:
        observations = pd.read_sql_query(
            """
            SELECT hour_start, temperature_f
            FROM hourly_observations
            WHERE hour_start < ?
            ORDER BY hour_start
            """,
            connection,
            params=(utc_hour_key(current_hour),),
        )
    if observations.empty:
        raise ValueError("No hourly observations are available to train the baseline")

    hours = pd.to_datetime(observations["hour_start"], utc=True)
    temperatures = pd.Series(
        observations["temperature_f"].to_numpy(),
        index=pd.DatetimeIndex(hours),
        name="observed_temperature",
    )
    target_hours = pd.Series(temperatures.index, index=temperatures.index)
    previous_is_consecutive = target_hours.diff().eq(pd.Timedelta(hours=1))
    local_hours = temperatures.index.tz_convert(LOCAL_TIMEZONE).hour
    angles = [2 * math.pi * hour / 24 for hour in local_hours]
    features = pd.DataFrame(
        {
            "origin_temperature": temperatures.shift(1).where(
                previous_is_consecutive
            ),
            "hour_sin": [math.sin(angle) for angle in angles],
            "hour_cos": [math.cos(angle) for angle in angles],
        },
        index=temperatures.index,
    )
    training = features.assign(
        observed_temperature=temperatures
    ).dropna()
    if len(training) < MIN_HISTORICAL_HOURLY_ROWS:
        raise ValueError(
            "Need at least "
            f"{MIN_HISTORICAL_HOURLY_ROWS} consecutive hourly observations "
            "to train the historical hourly model"
        )

    split_index = max(
        1, min(int(len(training) * 0.8), len(training) - 2)
    )
    holdout_model = Ridge(alpha=1.0)
    holdout_model.fit(
        training.iloc[:split_index][HISTORICAL_HOURLY_PREDICTORS],
        training.iloc[:split_index]["observed_temperature"],
    )
    holdout_actual = training.iloc[split_index:]["observed_temperature"]
    holdout_prediction = pd.Series(
        holdout_model.predict(
            training.iloc[split_index:][HISTORICAL_HOURLY_PREDICTORS]
        ),
        index=holdout_actual.index,
    )
    date_range = (
        f"{holdout_actual.index.min():%Y-%m-%d %H:%M} to "
        f"{holdout_actual.index.max():%Y-%m-%d %H:%M} UTC"
    )

    model = Ridge(alpha=1.0)
    model.fit(
        training[HISTORICAL_HOURLY_PREDICTORS],
        training["observed_temperature"],
    )
    return model, holdout_actual, holdout_prediction, date_range


def _load_training_data(path: Path, before_hour: str) -> pd.DataFrame:
    query = """
        SELECT
            f.nws_forecast_temperature,
            f.origin_temperature,
            f.hour_sin,
            f.hour_cos,
            o.temperature_f AS observed_temperature
        FROM hourly_forecasts AS f
        JOIN hourly_observations AS o ON o.hour_start = f.target_hour
        WHERE f.target_hour < ?
        ORDER BY f.target_hour
    """
    with closing(sqlite3.connect(path)) as connection:
        return pd.read_sql_query(query, connection, params=(before_hour,))


def record_next_hour_forecast(
    path: Path,
    periods: list[dict],
    now_utc: datetime,
    latest_observed_temperature: float,
    historical_model: Ridge,
) -> tuple[datetime, float, float, float | None, int]:
    target_hour, nws_temperature = next_hour_forecast(periods, now_utc)
    local_hour = target_hour.astimezone(LOCAL_TIMEZONE)
    hour_angle = 2 * math.pi * local_hour.hour / 24
    current_hour = now_utc.replace(minute=0, second=0, microsecond=0)
    training = _load_training_data(path, utc_hour_key(current_hour))

    features = {
        "nws_forecast_temperature": nws_temperature,
        "origin_temperature": latest_observed_temperature,
        "hour_sin": math.sin(hour_angle),
        "hour_cos": math.cos(hour_angle),
    }
    historical_features = {
        "origin_temperature": latest_observed_temperature,
        "hour_sin": features["hour_sin"],
        "hour_cos": features["hour_cos"],
    }
    historical_prediction = float(
        historical_model.predict(
            pd.DataFrame(
                [historical_features],
                columns=HISTORICAL_HOURLY_PREDICTORS,
            )
        )[0]
    )
    online_prediction = None
    if len(training) >= MIN_HOURLY_TRAINING_SAMPLES:
        model = Ridge(alpha=1.0)
        model.fit(
            training[ONLINE_HOURLY_PREDICTORS],
            training["observed_temperature"],
        )
        online_prediction = float(
            model.predict(
                pd.DataFrame([features], columns=ONLINE_HOURLY_PREDICTORS)
            )[0]
        )

    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO hourly_forecasts (
                    target_hour, fetched_at, nws_forecast_temperature,
                    origin_temperature, hour_sin, hour_cos,
                    historical_prediction, online_prediction
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(target_hour) DO UPDATE SET
                    fetched_at = excluded.fetched_at,
                    nws_forecast_temperature = excluded.nws_forecast_temperature,
                    origin_temperature = excluded.origin_temperature,
                    hour_sin = excluded.hour_sin,
                    hour_cos = excluded.hour_cos,
                    historical_prediction = excluded.historical_prediction,
                    online_prediction = excluded.online_prediction
                """,
                (
                    utc_hour_key(target_hour),
                    now_utc.isoformat(),
                    nws_temperature,
                    latest_observed_temperature,
                    features["hour_sin"],
                    features["hour_cos"],
                    historical_prediction,
                    online_prediction,
                ),
            )

    return (
        target_hour,
        nws_temperature,
        historical_prediction,
        online_prediction,
        len(training),
    )


def load_completed_hourly_predictions(
    path: Path, before_hour: datetime
) -> pd.DataFrame:
    query = """
        SELECT
            f.target_hour,
            o.temperature_f AS actual_temperature,
            f.nws_forecast_temperature,
            f.historical_prediction,
            f.online_prediction
        FROM hourly_forecasts AS f
        JOIN hourly_observations AS o ON o.hour_start = f.target_hour
        WHERE f.target_hour < ?
        ORDER BY f.target_hour
    """
    with closing(sqlite3.connect(path)) as connection:
        return pd.read_sql_query(
            query,
            connection,
            params=(utc_hour_key(before_hour),),
        )
