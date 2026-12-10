import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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


def parse_month(value: str) -> tuple[int, int]:
    parts = value.split("-")
    if (
        len(parts) != 2
        or len(parts[0]) != 4
        or len(parts[1]) != 2
        or not parts[0].isdigit()
        or not parts[1].isdigit()
    ):
        raise argparse.ArgumentTypeError("Month must use YYYY-MM format.")
    year, month = int(parts[0]), int(parts[1])
    if month < 1 or month > 12:
        raise argparse.ArgumentTypeError("Month must be between 01 and 12.")
    return year, month


def make_month_backtest_predictions(
    weather: pd.DataFrame, year: int, month: int
) -> tuple[pd.Series, pd.Series, pd.Timestamp]:
    month_start = pd.Timestamp(year=year, month=month, day=1)
    next_month = month_start + pd.offsets.MonthBegin(1)
    training_data = make_training_data(weather, make_features(weather))
    target_dates = training_data.index + pd.Timedelta(days=1)
    train_mask = target_dates < month_start
    test_mask = (target_dates >= month_start) & (target_dates < next_month)
    train = training_data.loc[train_mask]
    test = training_data.loc[test_mask]

    if train.empty:
        raise ValueError(f"No training targets are available before {month_start:%Y-%m}.")
    if test.empty:
        raise ValueError(
            f"No consecutive daily observations are available to evaluate "
            f"{month_start:%Y-%m}."
        )

    model = Ridge(alpha=0.1)
    model.fit(train[PREDICTORS], train["target"])
    target_index = pd.DatetimeIndex(target_dates[test_mask], name="DATE")
    actual = pd.Series(test["target"].to_numpy(), index=target_index, name="actual")
    predictions = pd.Series(
        model.predict(test[PREDICTORS]),
        index=target_index,
        name="prediction",
    )
    last_training_target = target_dates[train_mask].max()
    return actual, predictions, last_training_target


def save_evaluation_chart(
    actual: pd.Series,
    predictions: pd.Series,
    output_path: Path,
    show: bool,
    pearson_r: float,
    r_squared: float,
    mae: float,
    rmse: float,
) -> None:
    background = "#FFF8FC"
    panel = "#FFFFFF"
    border = "#F0D8E8"
    text = "#4B3F5C"
    muted = "#8E819A"
    cyan = "#78C9DD"
    amber = "#F2A9B8"
    residuals = actual - predictions

    fig = plt.figure(figsize=(16, 10), facecolor=background)
    fig.text(
        0.055,
        0.955,
        "WEATHER  /  MODEL MONITOR",
        fontsize=22,
        fontweight="bold",
        color=text,
    )
    fig.text(
        0.055,
        0.922,
        "NEXT-DAY MAXIMUM TEMPERATURE     |     CHRONOLOGICAL HOLDOUT",
        fontsize=10,
        color=muted,
    )

    cards = [
        ("PEARSON R", f"{pearson_r:.3f}", "#8D78DB"),
        ("R-SQUARED", f"{r_squared:.3f}", "#69BFA6"),
        ("MEAN ABSOLUTE ERROR", f"{mae:.1f} F", "#E889A9"),
        ("ROOT MEAN SQUARED ERROR", f"{rmse:.1f} F", "#E6A15C"),
    ]
    for x, (label, value, accent) in zip((0.055, 0.285, 0.515, 0.745), cards):
        card = fig.add_axes([x, 0.785, 0.205, 0.105])
        card.set_axis_off()
        card.add_patch(
            FancyBboxPatch(
                (0, 0),
                1,
                1,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                transform=card.transAxes,
                facecolor=panel,
                edgecolor=border,
                linewidth=1,
                zorder=0,
            )
        )
        card.text(0.08, 0.72, label, fontsize=9, fontweight="bold", color=muted)
        card.text(0.08, 0.19, value, fontsize=23, fontweight="bold", color=accent)

    def style_panel(ax: plt.Axes, title: str) -> None:
        ax.set_facecolor(panel)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=text, pad=12)
        ax.tick_params(colors=muted, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(border)
        ax.grid(color=border, linewidth=0.7, alpha=0.75)
        ax.set_axisbelow(True)

    recent_actual = actual.tail(180)
    recent_predictions = predictions.loc[recent_actual.index]
    trend_ax = fig.add_axes([0.055, 0.405, 0.58, 0.32])
    style_panel(trend_ax, "HIGH TEMPERATURE  /  LAST 180 HOLDOUT DAYS")
    trend_ax.plot(
        recent_actual.index,
        recent_actual,
        color=cyan,
        linewidth=1.7,
        label="Actual",
    )
    trend_ax.plot(
        recent_predictions.index,
        recent_predictions,
        color=amber,
        linewidth=1.5,
        label="Model",
    )
    trend_ax.fill_between(
        recent_actual.index,
        recent_actual,
        recent_predictions,
        color=cyan,
        alpha=0.08,
    )
    trend_ax.set_ylabel("Daily high (F)", color=muted, fontsize=9)
    trend_ax.legend(
        loc="upper left",
        frameon=False,
        ncol=2,
        labelcolor=text,
        fontsize=8,
    )

    low = min(actual.min(), predictions.min())
    high = max(actual.max(), predictions.max())
    padding = max((high - low) * 0.04, 1)
    lower_bound = low - padding
    upper_bound = high + padding
    scatter_ax = fig.add_axes([0.66, 0.405, 0.29, 0.32])
    style_panel(scatter_ax, "FORECAST VS ACTUAL  /  ALL DAYS")
    scatter_ax.scatter(
        actual,
        predictions,
        s=9,
        alpha=0.3,
        color="#9B8AE8",
        edgecolors="none",
    )
    scatter_ax.plot(
        [lower_bound, upper_bound],
        [lower_bound, upper_bound],
        color="#E889A9",
        linewidth=1.7,
        linestyle="--",
        label="Ideal",
    )
    scatter_ax.set_xlim(lower_bound, upper_bound)
    scatter_ax.set_ylim(lower_bound, upper_bound)
    scatter_ax.set_aspect("equal", adjustable="box")
    scatter_ax.set_xlabel("Actual (F)", color=muted, fontsize=9)
    scatter_ax.set_ylabel("Predicted (F)", color=muted, fontsize=9)
    scatter_ax.legend(
        loc="lower right",
        frameon=False,
        labelcolor=text,
        fontsize=8,
    )

    histogram_ax = fig.add_axes([0.055, 0.075, 0.43, 0.245])
    style_panel(histogram_ax, "ERROR DISTRIBUTION  /  ACTUAL - MODEL")
    histogram_ax.hist(
        residuals,
        bins=36,
        color=cyan,
        alpha=0.72,
        edgecolor=panel,
    )
    histogram_ax.axvline(
        0, color="#9B8AE8", linewidth=1.5, linestyle="--", label="Zero error"
    )
    histogram_ax.axvline(
        residuals.mean(),
        color="#E889A9",
        linewidth=1.5,
        label=f"Mean {residuals.mean():+.1f} F",
    )
    histogram_ax.set_xlabel("Forecast error (F)", color=muted, fontsize=9)
    histogram_ax.set_ylabel("Days", color=muted, fontsize=9)
    histogram_ax.legend(
        loc="upper right",
        frameon=False,
        labelcolor=text,
        fontsize=8,
    )

    residual_ax = fig.add_axes([0.515, 0.075, 0.435, 0.245])
    style_panel(residual_ax, "ROLLING FORECAST ERROR  /  30 OBSERVATIONS")
    rolling_error = residuals.rolling(window=30, min_periods=1).mean().tail(180)
    residual_ax.axhline(0, color="#E6A15C", linewidth=1.2, linestyle="--")
    residual_ax.plot(rolling_error.index, rolling_error, color="#9B8AE8", linewidth=1.7)
    residual_ax.fill_between(
        rolling_error.index,
        rolling_error,
        0,
        color="#9B8AE8",
        alpha=0.18,
    )
    residual_ax.set_ylabel("Mean error (F)", color=muted, fontsize=9)

    fig.savefig(output_path, dpi=180, facecolor=background)
    if show:
        plt.show()
    plt.close(fig)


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
    parser.add_argument(
        "--chart",
        type=Path,
        default=Path(__file__).with_name("weather_model_performance.png"),
        help="Where to save the holdout chart",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the chart without opening a display window",
    )
    parser.add_argument(
        "--backtest-month",
        type=parse_month,
        metavar="YYYY-MM",
        help=(
            "Backtest daily highs for one month using only earlier CSV targets "
            "(for example, 2026-11)"
        ),
    )
    args = parser.parse_args()

    weather = load_weather(args.data)
    if args.backtest_month is not None:
        year, month = args.backtest_month
        actual, predictions, last_training_target = make_month_backtest_predictions(
            weather, year, month
        )
        mae = mean_absolute_error(actual, predictions)
        rmse = mean_squared_error(actual, predictions) ** 0.5
        pearson_r = actual.corr(predictions)
        r_squared = r2_score(actual, predictions)
        save_evaluation_chart(
            actual,
            predictions,
            args.chart,
            not args.no_show,
            pearson_r,
            r_squared,
            mae,
            rmse,
        )

        print(
            f"Historical-only daily-high backtest ({len(actual)} available "
            f"target days, {year:04d}-{month:02d}):"
        )
        print(f"  Training targets through: {last_training_target:%Y-%m-%d}")
        for target_date in actual.index:
            error = predictions.loc[target_date] - actual.loc[target_date]
            print(
                f"  {target_date:%Y-%m-%d}: predicted "
                f"{predictions.loc[target_date]:.1f} F, "
                f"actual {actual.loc[target_date]:.1f} F, "
                f"error {error:+.1f} F"
            )
        print(f"  Mean absolute error: {mae:.1f} F")
        print(f"  Root mean squared error: {rmse:.1f} F")
        print(f"Chart saved to: {args.chart}")
        return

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
    predicted_series = pd.Series(test_predictions, index=test.index)
    mae = mean_absolute_error(test["target"], test_predictions)
    rmse = mean_squared_error(test["target"], test_predictions) ** 0.5
    pearson_r = test["target"].corr(predicted_series)
    r_squared = r2_score(test["target"], test_predictions)
    save_evaluation_chart(
        test["target"],
        predicted_series,
        args.chart,
        not args.no_show,
        pearson_r,
        r_squared,
        mae,
        rmse,
    )

    prediction_rows = features.dropna(subset=PREDICTORS)
    if prediction_rows.empty:
        raise ValueError("No complete weather record is available for a prediction.")
    latest_date = prediction_rows.index[-1]
    model.fit(training_data[PREDICTORS], training_data["target"])
    prediction = model.predict(prediction_rows.loc[[latest_date], PREDICTORS])[0]

    print(f"Chronological holdout ({len(test)} days):")
    print(f"  Pearson r: {pearson_r:.3f}")
    print(f"  R-squared: {r_squared:.3f}")
    print(f"  Mean absolute error: {mae:.1f} F")
    print(f"  Root mean squared error: {rmse:.1f} F")
    print(f"Chart saved to: {args.chart}")
    print(f"Latest observation: {latest_date:%Y-%m-%d}")
    print(
        f"Predicted high for {(latest_date + pd.Timedelta(days=1)):%Y-%m-%d}: "
        f"{prediction:.1f} F"
    )


if __name__ == "__main__":
    main()
