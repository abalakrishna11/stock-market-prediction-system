# Changes & Bug Fixes

## Critical Bug Fixes

1. **Tweet.py** — Fixed broken file: the original had `constants.py` content merged into `Tweet.py` due to a missing newline in requirements.txt. Separated correctly.

2. **constants.py** — Removed publicly exposed API keys. Added placeholder structure.

3. **requirements.txt** — Removed broken Anaconda URL for tweet-preprocessor. Fixed outdated/conflicting package versions. Added proper semantic versioning.

4. **main.py: matplotlib backend** — Added `matplotlib.use('Agg')` BEFORE `import matplotlib.pyplot`. Without this, the app crashes on servers with no display (no GUI backend available).

5. **main.py: yfinance API** — Fixed `yf.download()` call for newer yfinance (2.x): added `progress=False`, `auto_adjust=True`, and MultiIndex column flattening. Old code broke with newer yfinance versions.

6. **main.py: neg counter** — `neg` was initialized to `1` instead of `0` in sentiment analysis, causing all negative counts to be inflated by 1.

7. **main.py: ARIMA prediction index** — Used `predictions[-2]` (second-to-last) as "tomorrow's" prediction. Fixed to use `predictions[-1]` (the actual last prediction).

8. **main.py: df.fillna()** — Used deprecated `Quantity_date.bfill()` without method argument; fixed to explicit `fillna(method='bfill')`.

9. **main.py: NLTK** — Added `punkt_tab` download (required by newer NLTK versions alongside `punkt`).

10. **main.py: LSTM verbose** — Set `verbose=0` in `model.fit()` and `model.predict()` to stop cluttering server logs.

11. **main.py: safe_val()** — Added safe extraction for stock values to prevent crashes when `today_stock` has NaN values.

12. **templates** — Removed all hardcoded `http://localhost/www/wordpress-5.6.2/wordpress/` URLs that pointed to a local WordPress install. Replaced with Flask routes.

13. **results.html** — Fixed broken tweet loop `{% for i in range(0,12) %} {{tw_list[i]}}` which crashes with an IndexError if fewer than 12 tweets are returned.

14. **results.html** — Fixed `jquery-RES.min.js ` (had a trailing space in filename, causing 404).

## New Features

1. **Autocomplete API** (`/api/autocomplete`) — Type a symbol and get real-time suggestions from the Yahoo Finance ticker CSV.

2. **Loading overlay** — Shows a spinner and step-by-step progress messages during prediction (LSTM can take 1-3 min).

3. **Health check endpoint** (`/health`) — Useful for deployment monitoring.

4. **7-Day Forecast Table** — Shows predicted prices with % change vs today's close price.

5. **Color-coded Recommendation** — BUY shows green, SELL shows red.

6. **Input normalization** — Stock ticker is now `.strip().upper()` so "aapl " works the same as "AAPL".

7. **Error page message** — Shows the actual error message on failure for easier debugging.

8. **Disclaimer banner** — Added "not financial advice" disclaimer in sidebar and recommendation card.

9. **About section** — Explains the three models used in plain English.

10. **Yahoo Finance deep-link** — Results page links directly to the stock on Yahoo Finance.

## Running the App

```bash
pip install -r requirements.txt
python main.py
```

Then open http://localhost:5000 in your browser.
