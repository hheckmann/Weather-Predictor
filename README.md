# Weather-Predictor
Predict the next day's maximum temperature from historical NOAA weather data.
The model follows the [Dataquest weather walkthrough](https://github.com/dataquestio/project-walkthroughs/blob/master/weather/weather.ipynb):
it engineers rolling and seasonal temperature features and fits a Ridge
regression model. It reports mean absolute and root mean squared errors on the
last 20% of dates, held out chronologically.

Install dependencies and run:

```powershell
python -m pip install -r requirements.txt
python Weather.py
```

By default, the script reads `localweather.csv` beside itself. Use
`--data path\to\file.csv` to select another NOAA-style CSV with `DATE`, `PRCP`,
`TMAX`, and `TMIN` columns. The printed forecast is for the calendar day after
the latest complete observation in the file; update the CSV to get a current
forecast. The script also opens a pastel, finance-inspired dashboard with metric
cards, actual-vs-predicted trends, and error diagnostics. It saves the chart as
`weather_model_performance.png`; use `--no-show` to save it without opening a
window, or `--chart path\to\chart.png` to choose another output path.

To evaluate the historical-CSV model on a specific month, use
`--backtest-month YYYY-MM`. For example:

```powershell
python Weather.py --backtest-month 2026-11 --no-show
```

This trains using target dates before the requested month, then predicts each
available next-day high in that month from the preceding day's CSV observations.
It reports per-day predictions and errors plus MAE and RMSE, and saves the chart
to `weather_model_performance.png`. Only consecutive dates with observed target
highs can be scored, so an incomplete month produces a partial backtest. This
mode uses the CSV only; it does not fetch or compare live weather.gov forecasts.

## Live weather.gov comparison

`LiveWeather.py` polls the [weather.gov API](https://www.weather.gov/documentation/services-web-API)
for Oakland International Airport hourly. It stores daily and hourly station
observations and forecasts in `live_weather.sqlite3`. The daily section keeps
the historical NOAA model and its fixed chronological holdout separate from
the daily NWS-updating model; that daily online model needs 30 completed days.

The dashboard also has a separate hourly section. It scores the NWS hourly
forecast against hourly observations, and compares a historical hourly Ridge
baseline with an online Ridge model trained on completed NWS forecast/observation
pairs. The historical hourly baseline is trained from the API's recent hourly
observations and reports a chronological holdout. Once the online model has 12
completed training pairs, both hourly models are scored on the same later
target hours. Hourly scores are not comparable to the daily-high scores.
Adjacent hours are correlated, so treat a two-day result as a pilot rather than
a long-term accuracy claim. More frequent polling does not create more
independent hourly targets; the default one-hour schedule collects one
next-hour forecast for each target hour.

```powershell
python LiveWeather.py
```

If Python is not on `PATH` but `uv` is available, run:

```powershell
uv run --with-requirements requirements.txt python LiveWeather.py
```

The command opens `weather_comparison_dashboard.html`; keep the process running
for the two-day collection window, starting as soon as possible. Each hourly
poll records the next-hour forecast; the hourly Ridge model needs 12 completed
pairs before it begins forecasting, and hourly comparison scores appear after
those forecasts also mature. Keep this process running without restarting so
the historical hourly baseline stays fixed for the collection window. The page
reloads both chart images every minute, and they are regenerated after each
successful API poll. The hourly dashboard shows the scheduled next poll date
and time in Oakland local time; `--once` runs show that no further poll is
scheduled. The configured interval is measured between poll starts. Daily-high
and hourly results are shown in separate sections. Press Ctrl+C to stop
collection.

Use `python LiveWeather.py --once` to make a single API poll and generate
`weather_comparison_dashboard.png`, `hourly_weather_model_performance.png`,
and `weather_comparison_dashboard.html` without opening the page. Use
`--interval-minutes 60` to set the polling cadence, or
`--no-open-dashboard` to run continuously without opening a browser. The API
collector needs an internet connection; the historical daily model continues
to use `localweather.csv`.
