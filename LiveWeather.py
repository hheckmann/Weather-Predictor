import argparse
import logging
import sqlite3
import time
import webbrowser
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from sklearn.linear_model import Ridge

from LiveDashboard import (
    DASHBOARD_PAGE,
    ForecastSnapshot,
    MIN_ONLINE_TRAINING_DAYS,
    Metrics,
    calculate_metrics,
    create_dashboard,
    create_hourly_dashboard,
)
from HourlyModel import (
    MIN_HOURLY_TRAINING_SAMPLES,
    initialize_hourly_tables,
    load_completed_hourly_predictions,
    record_next_hour_forecast,
    store_hourly_observations,
    train_historical_hourly_model,
    utc_hour_key,
)
from Weather import DATA_FILE, PREDICTORS, load_weather, make_features, make_training_data


API_BASE = "https://api.weather.gov"
LATITUDE = 37.7213
LONGITUDE = -122.2210
STATION_ID = "KOAK"
LOCAL_TIMEZONE = ZoneInfo("America/Los_Angeles")
POLL_INTERVAL_MINUTES = 60
OBSERVATION_LOOKBACK_DAYS = 7
DATABASE_FILE = Path(__file__).with_name("live_weather.sqlite3")
ONLINE_PREDICTORS = [
    "nws_forecast_high",
    "origin_high",
    "origin_low",
    "origin_7day_high_avg",
]


def request_json(
    session: requests.Session, url: str, params: dict[str, object] | None = None
) -> dict:
    response = session.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def to_fahrenheit(value: float, unit: str) -> float:
    if unit.lower() in {"f", "degf", "wmounit:degf"}:
        return value
    if unit.lower() in {"c", "degc", "wmounit:degc"}:
        return value * 9 / 5 + 32
    raise ValueError(f"Unsupported temperature unit from weather.gov: {unit}")


def forecast_high_for_date(periods: list[dict], target_date: date) -> float:
    temperatures = []
    for period in periods:
        start_time = datetime.fromisoformat(period["startTime"])
        if start_time.astimezone(LOCAL_TIMEZONE).date() != target_date:
            continue
        value = period.get("temperature")
        if value is not None:
            temperatures.append(to_fahrenheit(value, period["temperatureUnit"]))
    if not temperatures:
        raise ValueError(f"No hourly NWS forecast found for {target_date}")
    return max(temperatures)


def initialize_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    date TEXT PRIMARY KEY,
                    high_f REAL NOT NULL,
                    low_f REAL NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS forecasts (
                    target_date TEXT PRIMARY KEY,
                    origin_date TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    nws_forecast_high REAL NOT NULL,
                    origin_high REAL NOT NULL,
                    origin_low REAL NOT NULL,
                    origin_7day_high_avg REAL NOT NULL,
                    historical_prediction REAL NOT NULL,
                    online_prediction REAL
                )
                """
            )
    initialize_hourly_tables(path)


def fetch_observation_extremes(
    session: requests.Session, now_utc: datetime
) -> tuple[
    dict[str, tuple[float, float]],
    dict[str, list[float]],
    float,
]:
    url = f"{API_BASE}/stations/{STATION_ID}/observations"
    params: dict[str, object] | None = {
        "start": (now_utc - timedelta(days=OBSERVATION_LOOKBACK_DAYS)).isoformat(),
        "end": now_utc.isoformat(),
        "limit": 500,
    }
    daily: dict[str, tuple[float, float]] = {}
    hourly: dict[str, list[float]] = {}
    latest_reading: tuple[datetime, float] | None = None
    seen_urls: set[str] = set()

    while url:
        if url in seen_urls:
            raise RuntimeError("NWS observation pagination returned a repeated URL")
        seen_urls.add(url)
        response = request_json(session, url, params)
        params = None

        for feature in response.get("features", []):
            properties = feature["properties"]
            reading = properties.get("temperature") or {}
            value = reading.get("value")
            if value is None:
                continue
            timestamp = datetime.fromisoformat(
                properties["timestamp"].replace("Z", "+00:00")
            )
            if timestamp.tzinfo is None:
                raise ValueError("NWS observation timestamp is missing a timezone")
            timestamp_utc = timestamp.astimezone(timezone.utc)
            local_date = timestamp.astimezone(LOCAL_TIMEZONE).date().isoformat()
            temperature = to_fahrenheit(value, reading["unitCode"])
            high, low = daily.get(local_date, (temperature, temperature))
            daily[local_date] = (max(high, temperature), min(low, temperature))
            hour_start = timestamp_utc.replace(minute=0, second=0, microsecond=0)
            hourly.setdefault(utc_hour_key(hour_start), []).append(temperature)
            if latest_reading is None or timestamp_utc > latest_reading[0]:
                latest_reading = (timestamp_utc, temperature)

        url = response.get("pagination", {}).get("next")

    if latest_reading is None:
        raise ValueError(f"No usable temperature observations were returned for {STATION_ID}")
    return daily, hourly, latest_reading[1]


def store_observations(
    path: Path, daily: dict[str, tuple[float, float]]
) -> None:
    if not daily:
        raise ValueError(f"No usable temperature observations were returned for {STATION_ID}")

    rows = [(day, high, low) for day, (high, low) in daily.items()]
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.executemany(
                """
                INSERT INTO observations (date, high_f, low_f)
                VALUES (?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    high_f = MAX(observations.high_f, excluded.high_f),
                    low_f = MIN(observations.low_f, excluded.low_f)
                """,
                rows,
            )


def load_api_weather(path: Path) -> pd.DataFrame:
    with closing(sqlite3.connect(path)) as connection:
        observations = pd.read_sql_query(
            "SELECT date, high_f, low_f FROM observations ORDER BY date",
            connection,
            parse_dates=["date"],
        )
    if observations.empty:
        raise ValueError("No API observations have been collected yet")
    observations = observations.set_index("date")
    return observations.rename(
        columns={"high_f": "temp_max", "low_f": "temp_min"}
    ).assign(precip=0.0)[["precip", "temp_max", "temp_min"]]


def load_online_training_data(path: Path, today: date) -> pd.DataFrame:
    query = """
        SELECT
            f.nws_forecast_high,
            f.origin_high,
            f.origin_low,
            f.origin_7day_high_avg,
            o.high_f AS observed_high
        FROM forecasts AS f
        JOIN observations AS o ON o.date = f.target_date
        WHERE f.target_date < ?
        ORDER BY f.target_date
    """
    with closing(sqlite3.connect(path)) as connection:
        return pd.read_sql_query(query, connection, params=(today.isoformat(),))


def load_completed_predictions(path: Path, today: date) -> pd.DataFrame:
    query = """
        SELECT
            f.target_date,
            o.high_f AS actual_high,
            f.historical_prediction,
            f.online_prediction
        FROM forecasts AS f
        JOIN observations AS o ON o.date = f.target_date
        WHERE f.target_date < ?
        ORDER BY f.target_date
    """
    with closing(sqlite3.connect(path)) as connection:
        return pd.read_sql_query(query, connection, params=(today.isoformat(),))


def score_line(samples: pd.DataFrame, prediction_column: str) -> str:
    samples = samples.dropna(subset=["actual_high", prediction_column])
    metrics = calculate_metrics(
        samples["actual_high"], samples[prediction_column]
    )
    if metrics["r"] is None or metrics["r2"] is None:
        return f"n={metrics['n']}, r/R2 not available yet"
    return (
        f"n={metrics['n']}, r={metrics['r']:.3f}, "
        f"R2={metrics['r2']:.3f}"
    )


def print_comparison(completed: pd.DataFrame, training_count: int) -> None:
    if completed.empty:
        print("Comparison scores: waiting for the first forecast day to complete.")
        print(
            f"API model training: {training_count}/{MIN_ONLINE_TRAINING_DAYS} "
            "paired days"
        )
        return

    shared = completed.dropna(
        subset=["historical_prediction", "online_prediction"]
    )
    if shared.empty:
        print("Historical model:", score_line(completed, "historical_prediction"))
        print(
            f"API model training: {training_count}/{MIN_ONLINE_TRAINING_DAYS} "
            "paired days; it starts forecasting after the minimum is reached."
        )
        return

    print(f"Same-day model comparison: {len(shared)} completed days")
    print("Historical model:", score_line(shared, "historical_prediction"))
    print("NWS-updating ML model:", score_line(shared, "online_prediction"))


def run_poll(
    session: requests.Session,
    database_path: Path,
    historical_weather: pd.DataFrame,
    historical_model: Ridge,
    historical_holdout: Metrics,
    historical_date_range: str,
    historical_hourly_model: Ridge | None,
    historical_hourly_holdout: Metrics | None,
    historical_hourly_date_range: str | None,
    next_poll_at: datetime | None,
) -> tuple[Ridge, Metrics, str]:
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc.astimezone(LOCAL_TIMEZONE)
    today = now_local.date()
    target_date = today + timedelta(days=1)

    points = request_json(
        session, f"{API_BASE}/points/{LATITUDE},{LONGITUDE}"
    )
    properties = points["properties"]
    station_list = request_json(session, properties["observationStations"])
    station_ids = {
        feature["properties"]["stationIdentifier"]
        for feature in station_list["features"]
    }
    if STATION_ID not in station_ids:
        raise RuntimeError(
            f"Expected matching historical-data station {STATION_ID} near Oakland"
        )

    hourly_forecast = request_json(session, properties["forecastHourly"])
    nws_high = forecast_high_for_date(
        hourly_forecast["properties"]["periods"], target_date
    )

    observations, hourly_observations, latest_temperature = (
        fetch_observation_extremes(session, now_utc)
    )
    store_observations(database_path, observations)
    store_hourly_observations(database_path, hourly_observations)
    if historical_hourly_model is None:
        (
            historical_hourly_model,
            hourly_holdout_actual,
            hourly_holdout_prediction,
            historical_hourly_date_range,
        ) = train_historical_hourly_model(database_path, now_utc)
        historical_hourly_holdout = calculate_metrics(
            hourly_holdout_actual, hourly_holdout_prediction
        )
    if (
        historical_hourly_model is None
        or historical_hourly_holdout is None
        or historical_hourly_date_range is None
    ):
        raise RuntimeError("Historical hourly model state is incomplete")

    (
        target_hour,
        nws_hourly_temperature,
        historical_hourly_prediction,
        hourly_online_prediction,
        hourly_training_count,
    ) = record_next_hour_forecast(
        database_path,
        hourly_forecast["properties"]["periods"],
        now_utc,
        latest_temperature,
        historical_hourly_model,
    )
    current_hour = now_utc.replace(minute=0, second=0, microsecond=0)
    completed_hourly = load_completed_hourly_predictions(
        database_path, current_hour
    )

    api_weather = load_api_weather(database_path)
    origin_date = pd.Timestamp(today)
    if origin_date not in api_weather.index:
        raise ValueError(f"No NWS temperature observations available for {today}")

    today_observation = api_weather.loc[origin_date]
    recent_highs = api_weather.loc[
        api_weather.index >= origin_date - pd.Timedelta(days=6), "temp_max"
    ]
    origin_high = float(today_observation["temp_max"])
    origin_low = float(today_observation["temp_min"])
    origin_7day_high_avg = float(recent_highs.mean())

    combined_weather = pd.concat(
        [
            historical_weather.loc[
                ~historical_weather.index.isin(api_weather.index)
            ],
            api_weather,
        ]
    ).sort_index()
    origin_features = make_features(combined_weather).loc[
        [origin_date], PREDICTORS
    ]
    if origin_features.isna().any(axis=None):
        raise ValueError(f"Could not build complete historical-model features for {today}")
    historical_prediction = float(historical_model.predict(origin_features)[0])

    online_training = load_online_training_data(database_path, today)
    online_prediction = None
    if len(online_training) >= MIN_ONLINE_TRAINING_DAYS:
        online_model = Ridge(alpha=0.1)
        online_model.fit(
            online_training[ONLINE_PREDICTORS],
            online_training["observed_high"],
        )
        online_input = pd.DataFrame(
            [
                {
                    "nws_forecast_high": nws_high,
                    "origin_high": origin_high,
                    "origin_low": origin_low,
                    "origin_7day_high_avg": origin_7day_high_avg,
                }
            ]
        )
        online_prediction = float(online_model.predict(online_input)[0])

    # Keep one forecast per target date and stop updating it when that local day begins.
    with closing(sqlite3.connect(database_path)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO forecasts (
                    target_date, origin_date, fetched_at, nws_forecast_high,
                    origin_high, origin_low, origin_7day_high_avg,
                    historical_prediction, online_prediction
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(target_date) DO UPDATE SET
                    origin_date = excluded.origin_date,
                    fetched_at = excluded.fetched_at,
                    nws_forecast_high = excluded.nws_forecast_high,
                    origin_high = excluded.origin_high,
                    origin_low = excluded.origin_low,
                    origin_7day_high_avg = excluded.origin_7day_high_avg,
                    historical_prediction = excluded.historical_prediction,
                    online_prediction = excluded.online_prediction
                """,
                (
                    target_date.isoformat(),
                    today.isoformat(),
                    now_utc.isoformat(),
                    nws_high,
                    origin_high,
                    origin_low,
                    origin_7day_high_avg,
                    historical_prediction,
                    online_prediction,
                ),
            )

    print(
        f"{now_local:%Y-%m-%d %H:%M %Z} | {target_date} high: "
        f"NWS {nws_high:.1f} F, historical ML {historical_prediction:.1f} F, "
        f"online ML "
        f"{f'{online_prediction:.1f} F' if online_prediction is not None else 'warming up'}"
    )
    completed = load_completed_predictions(database_path, today)
    print_comparison(completed, len(online_training))
    latest_forecast: ForecastSnapshot = {
        "target_date": target_date.isoformat(),
        "nws_high": nws_high,
        "historical_prediction": historical_prediction,
        "online_prediction": online_prediction,
    }
    _, dashboard_page = create_dashboard(
        historical_holdout,
        historical_date_range,
        latest_forecast,
        completed,
        len(online_training),
    )
    create_hourly_dashboard(
        completed_hourly,
        hourly_training_count,
        historical_hourly_holdout,
        historical_hourly_date_range,
        target_hour,
        nws_hourly_temperature,
        historical_hourly_prediction,
        hourly_online_prediction,
        next_poll_at,
    )
    hourly_prediction_text = (
        f"{hourly_online_prediction:.1f} F"
        if hourly_online_prediction is not None
        else "warming up"
    )
    print(
        f"Next hourly target {target_hour.astimezone(LOCAL_TIMEZONE):%H:%M %Z}: "
        f"NWS {nws_hourly_temperature:.1f} F, historical ML "
        f"{historical_hourly_prediction:.1f} F, online ML {hourly_prediction_text} "
        f"({hourly_training_count}/{MIN_HOURLY_TRAINING_SAMPLES} training pairs)"
    )
    print(f"Dashboard refreshed: {dashboard_page}")
    return (
        historical_hourly_model,
        historical_hourly_holdout,
        historical_hourly_date_range,
    )


def train_historical_model(
    path: Path,
) -> tuple[pd.DataFrame, Ridge, Metrics, str]:
    weather = load_weather(path)
    training = make_training_data(weather, make_features(weather))
    if len(training) < 2:
        raise ValueError(
            f"Not enough consecutive weather data in {path} for a holdout."
        )

    split_index = max(1, min(int(len(training) * 0.8), len(training) - 1))
    holdout_model = Ridge(alpha=0.1)
    holdout_model.fit(
        training.iloc[:split_index][PREDICTORS],
        training.iloc[:split_index]["target"],
    )
    holdout_actual = training.iloc[split_index:]["target"]
    holdout_prediction = pd.Series(
        holdout_model.predict(training.iloc[split_index:][PREDICTORS]),
        index=holdout_actual.index,
    )
    holdout_metrics = calculate_metrics(holdout_actual, holdout_prediction)
    holdout_date_range = (
        f"{holdout_actual.index.min().date()} to "
        f"{holdout_actual.index.max().date()}"
    )

    model = Ridge(alpha=0.1)
    model.fit(training[PREDICTORS], training["target"])
    return weather, model, holdout_metrics, holdout_date_range


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Poll weather.gov hourly and compare historical and online ML forecasts."
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=DATA_FILE,
        help="Historical NOAA CSV for the baseline model",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=DATABASE_FILE,
        help="SQLite file for persistent forecasts and observations",
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=POLL_INTERVAL_MINUTES,
        help="Polling interval in minutes (default: 60)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Poll once instead of continuing on the hourly schedule",
    )
    parser.add_argument(
        "--no-open-dashboard",
        action="store_true",
        help="Do not automatically open the live dashboard page",
    )
    args = parser.parse_args()
    if args.interval_minutes < 1:
        parser.error("--interval-minutes must be at least 1")

    initialize_database(args.database)
    (
        historical_weather,
        historical_model,
        historical_holdout,
        historical_date_range,
    ) = train_historical_model(args.history)
    dashboard_opened = False
    historical_hourly_model: Ridge | None = None
    historical_hourly_holdout: Metrics | None = None
    historical_hourly_date_range: str | None = None
    with requests.Session() as session:
        session.headers.update(
            {
                "User-Agent": (
                    "Weather-Predictor/1.0 "
                    "(https://github.com/hheckmann/Weather-Predictor)"
                ),
                "Accept": "application/geo+json",
            }
        )
        while True:
            next_poll_at = (
                None
                if args.once
                else datetime.now(timezone.utc)
                + timedelta(minutes=args.interval_minutes)
            )
            try:
                (
                    historical_hourly_model,
                    historical_hourly_holdout,
                    historical_hourly_date_range,
                ) = run_poll(
                    session,
                    args.database,
                    historical_weather,
                    historical_model,
                    historical_holdout,
                    historical_date_range,
                    historical_hourly_model,
                    historical_hourly_holdout,
                    historical_hourly_date_range,
                    next_poll_at,
                )
                if (
                    not args.once
                    and not args.no_open_dashboard
                    and not dashboard_opened
                ):
                    if not webbrowser.open(DASHBOARD_PAGE.resolve().as_uri()):
                        logging.warning(
                            "Could not open the dashboard automatically; open %s",
                            DASHBOARD_PAGE,
                        )
                    dashboard_opened = True
            except requests.RequestException:
                if args.once:
                    raise
                logging.exception(
                    "Weather.gov request failed; the next poll will retry."
                )
            if args.once:
                break
            if next_poll_at is None:
                raise RuntimeError("Continuous polling requires a next-poll time")
            remaining_seconds = (
                next_poll_at - datetime.now(timezone.utc)
            ).total_seconds()
            if remaining_seconds > 0:
                time.sleep(remaining_seconds)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()
