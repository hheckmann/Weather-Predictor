from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DASHBOARD_IMAGE = Path(__file__).with_name("weather_comparison_dashboard.png")
DASHBOARD_PAGE = Path(__file__).with_name("weather_comparison_dashboard.html")
MIN_METRIC_SAMPLE = 2
MIN_ONLINE_TRAINING_DAYS = 30


class Metrics(TypedDict):
    n: int
    r: float | None
    r2: float | None
    mae: float | None
    rmse: float | None


def calculate_metrics(
    actual: pd.Series, predicted: pd.Series
) -> Metrics:
    count = len(actual)
    if count == 0:
        return {"n": 0, "r": None, "r2": None, "mae": None, "rmse": None}

    r_value: float | None = None
    r_squared: float | None = None
    if count >= MIN_METRIC_SAMPLE:
        correlation = actual.corr(predicted)
        if pd.notna(correlation):
            r_value = float(correlation)
        r_squared = float(r2_score(actual, predicted))

    return {
        "n": count,
        "r": r_value,
        "r2": r_squared,
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
    }


def metric_text(value: float | int | None, suffix: str = "") -> str:
    if value is None:
        return "Need more days"
    if isinstance(value, int):
        return f"{value}{suffix}"
    return f"{value:.3f}{suffix}" if not suffix else f"{value:.1f}{suffix}"


def _metric_card(
    fig: plt.Figure,
    position: list[float],
    title: str,
    subtitle: str,
    metrics: Metrics | None,
    accent: str,
    status: str | None = None,
) -> None:
    ax = fig.add_axes(position)
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            transform=ax.transAxes,
            facecolor="#FFFFFF",
            edgecolor="#F0D8E8",
            linewidth=1.2,
            zorder=0,
        )
    )
    ax.text(0.045, 0.83, title, fontsize=12, fontweight="bold", color=accent)
    ax.text(0.045, 0.68, subtitle, fontsize=9, color="#8E819A")

    if metrics is None:
        ax.text(0.045, 0.40, status or "Collecting live forecast/observation pairs", fontsize=11, color="#4B3F5C")
        ax.text(
            0.045,
            0.20,
            "Pearson r and R-squared appear after matched days are collected.",
            fontsize=9,
            color="#8E819A",
        )
        return

    rows = [
        ("PEARSON R", metric_text(metrics["r"])),
        ("R-SQUARED", metric_text(metrics["r2"])),
        ("MAE", metric_text(metrics["mae"], " F")),
        ("RMSE", metric_text(metrics["rmse"], " F")),
    ]
    for (x, y), (label, value) in zip(
        ((0.045, 0.45), (0.53, 0.45), (0.045, 0.14), (0.53, 0.14)),
        rows,
    ):
        ax.text(x, y + 0.10, label, fontsize=8, fontweight="bold", color="#8E819A")
        ax.text(x, y - 0.02, value, fontsize=17, fontweight="bold", color="#4B3F5C")


def _style_plot(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#4B3F5C", pad=10)
    ax.tick_params(colors="#8E819A", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#F0D8E8")
    ax.grid(color="#F0D8E8", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)


def create_dashboard(
    historical_holdout: Metrics,
    historical_date_range: str,
    completed: pd.DataFrame,
    training_count: int,
) -> tuple[Path, Path]:
    shared = completed.dropna(
        subset=["actual_high", "historical_prediction", "online_prediction"]
    ).copy()
    if not shared.empty:
        historical_live_metrics = calculate_metrics(
            shared["actual_high"], shared["historical_prediction"]
        )
        online_live_metrics = calculate_metrics(
            shared["actual_high"], shared["online_prediction"]
        )
        date_range = (
            f"{shared['target_date'].iloc[0]} to "
            f"{shared['target_date'].iloc[-1]} | {len(shared)} matched days"
        )
        historical_title = "HISTORICAL ML | LIVE MATCHED DAYS"
        online_title = "NWS-UPDATING ML | SAME DAYS"
        historical_subtitle = date_range
        online_subtitle = date_range
    else:
        historical_live_metrics = historical_holdout
        online_live_metrics = None
        historical_title = "HISTORICAL NOAA MODEL"
        online_title = "LIVE NWS MODEL"
        historical_subtitle = (
            f"Fixed chronological holdout | {historical_holdout['n']} days | "
            f"{historical_date_range}"
        )
        online_subtitle = "Forecast-vs-observation model | Oakland airport (KOAK)"

    background = "#FFF8FC"
    fig = plt.figure(figsize=(16, 10), facecolor=background)
    fig.text(
        0.055,
        0.955,
        "WEATHER MODEL ACCURACY",
        fontsize=22,
        fontweight="bold",
        color="#4B3F5C",
    )
    fig.text(
        0.055,
        0.922,
        "HISTORICAL BENCHMARK  vs.  CONTINUOUS WEATHER.GOV MODEL",
        fontsize=10,
        color="#8E819A",
    )
    fig.text(
        0.945,
        0.955,
        f"LIVE TRAINING  {training_count}/{MIN_ONLINE_TRAINING_DAYS} DAYS",
        fontsize=9,
        fontweight="bold",
        color="#69A992",
        ha="right",
    )

    status = (
        f"Online model warming up: {training_count}/{MIN_ONLINE_TRAINING_DAYS} "
        "completed NWS training days."
        if training_count < MIN_ONLINE_TRAINING_DAYS
        else "Online model is trained; waiting for completed forecasts to score."
    )
    _metric_card(
        fig,
        [0.055, 0.68, 0.43, 0.20],
        historical_title,
        historical_subtitle,
        historical_live_metrics,
        "#8D78DB",
    )
    _metric_card(
        fig,
        [0.515, 0.68, 0.43, 0.20],
        online_title,
        online_subtitle,
        online_live_metrics,
        "#69A992",
        status,
    )

    forecast_ax = fig.add_axes([0.055, 0.36, 0.89, 0.25])
    _style_plot(forecast_ax, "MATCHED DAILY HIGHS | ACTUAL VS BOTH MODELS")
    if shared.empty:
        forecast_ax.text(
            0.5,
            0.5,
            "Live comparison begins after NWS forecasts mature into observed highs.",
            ha="center",
            va="center",
            transform=forecast_ax.transAxes,
            color="#8E819A",
            fontsize=11,
        )
    else:
        recent = shared.tail(90)
        dates = pd.to_datetime(recent["target_date"])
        forecast_ax.plot(
            dates,
            recent["actual_high"],
            color="#4B3F5C",
            linewidth=1.8,
            label="Observed high",
        )
        forecast_ax.plot(
            dates,
            recent["historical_prediction"],
            color="#8D78DB",
            linewidth=1.5,
            label="Historical ML",
        )
        forecast_ax.plot(
            dates,
            recent["online_prediction"],
            color="#E889A9",
            linewidth=1.5,
            label="NWS-updating ML",
        )
        forecast_ax.set_ylabel("Daily high (F)", color="#8E819A", fontsize=9)
        forecast_ax.legend(
            loc="upper left",
            frameon=False,
            ncol=3,
            labelcolor="#4B3F5C",
            fontsize=8,
        )

        error_ax = fig.add_axes([0.055, 0.07, 0.89, 0.22])
        _style_plot(error_ax, "7-DAY ROLLING ABSOLUTE ERROR | LOWER IS BETTER")
        historical_error = (
            (shared["actual_high"] - shared["historical_prediction"])
            .abs()
            .rolling(window=7, min_periods=1)
            .mean()
        )
        online_error = (
            (shared["actual_high"] - shared["online_prediction"])
            .abs()
            .rolling(window=7, min_periods=1)
            .mean()
        )
        error_ax.plot(
            dates,
            historical_error.tail(90),
            color="#8D78DB",
            linewidth=1.6,
            label="Historical ML",
        )
        error_ax.plot(
            dates,
            online_error.tail(90),
            color="#E889A9",
            linewidth=1.6,
            label="NWS-updating ML",
        )
        error_ax.set_ylabel("Mean absolute error (F)", color="#8E819A", fontsize=9)
        error_ax.legend(
            loc="upper left",
            frameon=False,
            ncol=2,
            labelcolor="#4B3F5C",
            fontsize=8,
        )

    fig.savefig(DASHBOARD_IMAGE, dpi=180, facecolor=background)
    plt.close(fig)
    write_dashboard_page()
    return DASHBOARD_IMAGE, DASHBOARD_PAGE


def write_dashboard_page() -> None:
    page = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Weather Model Accuracy Dashboard</title>
  <style>
    body { margin: 0; padding: 18px; background: #fff8fc; color: #4b3f5c;
           font: 16px system-ui, sans-serif; }
    img { display: block; width: min(100%, 1800px); height: auto; margin: auto; }
  </style>
</head>
<body>
  <img id="dashboard" src="weather_comparison_dashboard.png"
       alt="Historical and live weather model accuracy dashboard">
  <script>
    const dashboard = document.getElementById("dashboard");
    setInterval(() => {
      dashboard.src = "weather_comparison_dashboard.png?refresh=" + Date.now();
    }, 60000);
  </script>
</body>
</html>
"""
    DASHBOARD_PAGE.write_text(page, encoding="utf-8")
