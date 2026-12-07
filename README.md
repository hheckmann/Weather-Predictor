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

## Live weather.gov comparison

`LiveWeather.py` polls the [weather.gov API](https://www.weather.gov/documentation/services-web-API)
for Oakland International Airport every hour. It stores daily high/low
summaries from hourly observations and the latest pre-day NWS forecast in
`live_weather.sqlite3`, then compares the historical CSV model with a Ridge
model retrained from the stored NWS forecast/observation pairs. The online
model starts forecasting after it has 30 completed training days. The live
dashboard keeps the historical model and NWS-updating model in separate,
clearly labeled sections. Once both models have completed forecasts, their
Pearson r, R2, MAE, and RMSE use exactly the same target dates. Until then, the
historical section shows its fixed chronological holdout and the live section
shows its warm-up status.

```powershell
python LiveWeather.py
```

The command opens `weather_comparison_dashboard.html`; keep the process running
to collect hourly updates. The page reloads its chart image every minute, and
the image and metrics are regenerated after each successful API poll. The
dashboard includes same-date actual-vs-predicted highs and a 7-day rolling
absolute-error comparison. Press Ctrl+C to stop collection.

Use `python LiveWeather.py --once` to make a single API poll and generate
`weather_comparison_dashboard.png` and `weather_comparison_dashboard.html`
without opening the page. Use `--interval-minutes 60` to set the polling
cadence, or `--no-open-dashboard` to run continuously without opening a
browser. The API collector needs an internet connection; the historical model
continues to use `localweather.csv`.
