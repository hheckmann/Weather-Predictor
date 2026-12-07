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
