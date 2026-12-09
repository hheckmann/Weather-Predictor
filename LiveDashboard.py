from datetime import datetime
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from HourlyModel import MIN_HOURLY_TRAINING_SAMPLES


DASHBOARD_IMAGE = Path(__file__).with_name("weather_comparison_dashboard.png")
DASHBOARD_HOURLY_IMAGE = Path(__file__).with_name(
    "hourly_weather_model_performance.png"
)
DASHBOARD_PAGE = Path(__file__).with_name("weather_comparison_dashboard.html")
MIN_METRIC_SAMPLE = 2
MIN_ONLINE_TRAINING_DAYS = 30
LOCAL_TIMEZONE = ZoneInfo("America/Los_Angeles")


class Metrics(TypedDict):
    n: int
    r: float | None
    r2: float | None
    mae: float | None
    rmse: float | None


class ForecastSnapshot(TypedDict):
    target_date: str
    nws_high: float
    historical_prediction: float
    online_prediction: float | None


def create_hourly_dashboard(
    completed: pd.DataFrame,
    training_count: int,
    historical_holdout: Metrics,
    historical_date_range: str,
    target_hour: datetime,
    nws_temperature: float,
    historical_prediction: float,
    online_prediction: float | None,
    next_poll_at: datetime | None,
) -> Path:
    paired = completed.dropna(
        subset=[
            "actual_temperature",
            "historical_prediction",
            "nws_forecast_temperature",
        ]
    ).copy()
    scored = paired.dropna(subset=["online_prediction"])
    if not scored.empty:
        historical_metrics = calculate_metrics(
            scored["actual_temperature"], scored["historical_prediction"]
        )
        online_metrics = calculate_metrics(
            scored["actual_temperature"], scored["online_prediction"]
        )
        scored_hours = pd.to_datetime(
            scored["target_hour"], utc=True
        ).dt.tz_convert(LOCAL_TIMEZONE)
        historical_subtitle = (
            f"Same {len(scored)} target hours | "
            f"{scored_hours.iloc[0]:%b %d %H:%M} to "
            f"{scored_hours.iloc[-1]:%b %d %H:%M}"
        )
    else:
        historical_metrics = historical_holdout
        online_metrics = None
        historical_subtitle = (
            f"Recent NWS observation holdout | {historical_holdout['n']} hours | "
            f"{historical_date_range}"
        )

    target_local = target_hour.astimezone(LOCAL_TIMEZONE)
    latest_online = (
        f"{online_prediction:.1f} F" if online_prediction is not None else "training"
    )
    current_summary = (
        f"Target {target_local:%b %d %H:%M %Z} | NWS {nws_temperature:.1f} F | "
        f"Historical {historical_prediction:.1f} F | Online {latest_online}"
    )
    next_poll_text = (
        f"NEXT POLL {next_poll_at.astimezone(LOCAL_TIMEZONE):%b %d, %Y %I:%M %p %Z}"
        if next_poll_at is not None
        else "NEXT POLL NOT SCHEDULED (--once)"
    )

    background = "#FFF8FC"
    fig = plt.figure(figsize=(16, 10), facecolor=background)
    fig.text(
        0.055,
        0.955,
        "HISTORICAL HOURLY VS LIVE-UPDATING MODEL",
        fontsize=20,
        fontweight="bold",
        color="#4B3F5C",
    )
    fig.text(
        0.055,
        0.922,
        "HOURLY TEMPERATURE  |  SEPARATE FROM DAILY-HIGH METRICS",
        fontsize=10,
        color="#8E819A",
    )
    fig.text(
        0.945,
        0.922,
        next_poll_text,
        fontsize=9,
        fontweight="bold",
        color="#69A992",
        ha="right",
    )
    fig.text(
        0.945,
        0.955,
        f"LIVE TRAINING  {training_count}/{MIN_HOURLY_TRAINING_SAMPLES} PAIRS",
        fontsize=9,
        fontweight="bold",
        color="#69A992",
        ha="right",
    )

    if training_count < MIN_HOURLY_TRAINING_SAMPLES:
        online_status = (
            f"Training from completed hourly pairs: {training_count}/"
            f"{MIN_HOURLY_TRAINING_SAMPLES}."
        )
    elif online_metrics is None:
        online_status = "Online model is ready; waiting for its forecast hour to mature."
    else:
        online_status = None
    _metric_card(
        fig,
        [0.055, 0.68, 0.43, 0.20],
        "HISTORICAL HOURLY RIDGE",
        historical_subtitle,
        historical_metrics,
        "#8D78DB",
    )
    _metric_card(
        fig,
        [0.515, 0.68, 0.43, 0.20],
        "NWS-UPDATING HOURLY RIDGE",
        current_summary,
        online_metrics,
        "#69A992",
        online_status,
    )

    trend_ax = fig.add_axes([0.055, 0.36, 0.89, 0.25])
    _style_plot(trend_ax, "MATCHED HOURLY TEMPERATURE | ACTUAL VS BOTH MODELS")
    if paired.empty:
        trend_ax.text(
            0.5,
            0.5,
            "Live comparison starts when forecast hours have observed temperatures.",
            ha="center",
            va="center",
            transform=trend_ax.transAxes,
            color="#8E819A",
            fontsize=11,
        )
        _style_empty_plot(trend_ax)
    else:
        recent = paired.tail(48)
        dates = pd.to_datetime(recent["target_hour"], utc=True).dt.tz_convert(
            LOCAL_TIMEZONE
        )
        trend_ax.plot(
            dates,
            recent["actual_temperature"],
            color="#4B3F5C",
            linewidth=1.8,
            label="Observed temperature",
        )
        trend_ax.plot(
            dates,
            recent["historical_prediction"],
            color="#8D78DB",
            linewidth=1.5,
            label="Historical hourly Ridge",
        )
        trend_ax.plot(
            dates,
            recent["online_prediction"],
            color="#E889A9",
            linewidth=1.5,
            label="NWS-updating Ridge",
        )
        trend_ax.plot(
            dates,
            recent["nws_forecast_temperature"],
            color="#69A992",
            linewidth=1.2,
            linestyle="--",
            label="Raw NWS forecast",
        )
        trend_ax.set_ylabel("Temperature (F)", color="#8E819A", fontsize=9)
        trend_ax.legend(
            loc="upper left",
            frameon=False,
            ncol=4,
            labelcolor="#4B3F5C",
            fontsize=8,
        )

    error_ax = fig.add_axes([0.055, 0.07, 0.89, 0.22])
    _style_plot(error_ax, "6-HOUR ROLLING ABSOLUTE ERROR | SAME TARGET HOURS")
    if paired.empty:
        error_ax.text(
            0.5,
            0.5,
            "Error trends will appear as hourly forecasts mature.",
            ha="center",
            va="center",
            transform=error_ax.transAxes,
            color="#8E819A",
            fontsize=11,
        )
        _style_empty_plot(error_ax)
    else:
        error_samples = scored.tail(48) if not scored.empty else paired.tail(48)
        dates = pd.to_datetime(error_samples["target_hour"], utc=True).dt.tz_convert(
            LOCAL_TIMEZONE
        )
        historical_error = (
            (
                error_samples["actual_temperature"]
                - error_samples["historical_prediction"]
            )
            .abs()
            .rolling(window=6, min_periods=1)
            .mean()
        )
        error_ax.plot(
            dates,
            historical_error,
            color="#8D78DB",
            linewidth=1.6,
            label="Historical hourly Ridge",
        )
        if not scored.empty:
            online_error = (
                (error_samples["actual_temperature"] - error_samples["online_prediction"])
                .abs()
                .rolling(window=6, min_periods=1)
                .mean()
            )
            error_ax.plot(
                dates,
                online_error,
                color="#E889A9",
                linewidth=1.6,
                label="NWS-updating Ridge",
            )
        error_ax.set_ylabel("Mean absolute error (F)", color="#8E819A", fontsize=9)
        error_ax.legend(
            loc="upper left",
            frameon=False,
            ncol=2,
            labelcolor="#4B3F5C",
            fontsize=8,
        )

    fig.text(
        0.055,
        0.025,
        "Both model metrics use the same completed hourly targets. Adjacent hours are correlated; treat short-window scores as a pilot.",
        fontsize=8,
        color="#8E819A",
    )
    fig.savefig(DASHBOARD_HOURLY_IMAGE, dpi=180, facecolor=background)
    plt.close(fig)
    write_dashboard_page()
    return DASHBOARD_HOURLY_IMAGE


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
        return "Need more samples"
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
        ax.text(
            0.045,
            0.40,
            status or "Collecting live forecast/observation pairs",
            fontsize=11,
            color="#4B3F5C",
        )
        ax.text(
            0.045,
            0.20,
            "Pearson r and R-squared appear after enough matched samples.",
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
    ax.set_title(
        title,
        loc="left",
        fontsize=11,
        fontweight="bold",
        color="#4B3F5C",
        pad=10,
    )
    ax.tick_params(colors="#8E819A", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#F0D8E8")
    ax.grid(color="#F0D8E8", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)


def create_dashboard(
    historical_holdout: Metrics,
    historical_date_range: str,
    latest_forecast: ForecastSnapshot,
    completed: pd.DataFrame,
    training_count: int,
) -> tuple[Path, Path]:
    online_forecast = (
        f"{latest_forecast['online_prediction']:.1f} F"
        if latest_forecast["online_prediction"] is not None
        else "warming up"
    )
    forecast_summary = (
        f"Next {latest_forecast['target_date']} | "
        f"NWS {latest_forecast['nws_high']:.1f} F | "
        f"Historical {latest_forecast['historical_prediction']:.1f} F | "
        f"Live ML {online_forecast}"
    )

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
        online_subtitle = forecast_summary
    else:
        historical_live_metrics = historical_holdout
        online_live_metrics = None
        historical_title = "HISTORICAL NOAA MODEL"
        online_title = "LIVE NWS MODEL"
        historical_subtitle = (
            f"Fixed chronological holdout | {historical_holdout['n']} days | "
            f"{historical_date_range}"
        )
        online_subtitle = forecast_summary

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
        f"DAILY ONLINE TRAINING  {training_count}/{MIN_ONLINE_TRAINING_DAYS} DAYS",
        fontsize=9,
        fontweight="bold",
        color="#69A992",
        ha="right",
    )

    status = (
        f"Daily online model warming up: {training_count}/"
        f"{MIN_ONLINE_TRAINING_DAYS} completed NWS training days."
        if training_count < MIN_ONLINE_TRAINING_DAYS
        else "Daily online model is trained; waiting for forecasts to score."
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
        _style_empty_plot(forecast_ax)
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
    if shared.empty:
        error_ax.text(
            0.5,
            0.5,
            "Error trends will appear after both models have completed forecasts.",
            ha="center",
            va="center",
            transform=error_ax.transAxes,
            color="#8E819A",
            fontsize=11,
        )
        _style_empty_plot(error_ax)
    else:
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


def _style_empty_plot(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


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
    h2 { width: min(100%, 1800px); margin: 24px auto 8px; }
  </style>
</head>
<body>
  <img id="dashboard" src="weather_comparison_dashboard.png"
       alt="Historical daily-high weather model accuracy dashboard">
  <h2>Hourly live model - separate target and metrics</h2>
  <img id="hourly-dashboard" src="hourly_weather_model_performance.png"
       alt="Live hourly forecast accuracy dashboard">
  <script>
    const images = [
      ["dashboard", "weather_comparison_dashboard.png"],
      ["hourly-dashboard", "hourly_weather_model_performance.png"]
    ];
    setInterval(() => {
      for (const [id, file] of images) {
        document.getElementById(id).src = file + "?refresh=" + Date.now();
      }
    }, 60000);
  </script>
</body>
</html>
"""
    DASHBOARD_PAGE.write_text(page, encoding="utf-8")
