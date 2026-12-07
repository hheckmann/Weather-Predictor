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
model starts forecasting after it has 30 completed training days. Pearson r
and R2 are reported on the same completed dates for both models.

```powershell
python LiveWeather.py
```

Keep the process running to collect hourly updates; press Ctrl+C to stop it.
Use `python LiveWeather.py --once` to make a single API poll, or
`--interval-minutes 60` to set the polling cadence. The API collector needs an
internet connection; the existing historical model continues to use
`localweather.csv`.
