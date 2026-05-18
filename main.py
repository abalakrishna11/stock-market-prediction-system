# -*- coding: utf-8 -*-
"""
Stock Market Prediction Web App
Improved version with bug fixes and enhanced features
"""

# **************** IMPORT PACKAGES ********************
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import matplotlib
matplotlib.use('Agg')  # FIX: Must set backend BEFORE importing pyplot (prevents GUI errors on servers)
import matplotlib.pyplot as plt
plt.style.use('ggplot')
import math
from datetime import datetime
import datetime as dt
import yfinance as yf
from sklearn.linear_model import LinearRegression
from textblob import TextBlob
import constants as ct
from Tweet import Tweet
import nltk
import logging
import os
import json

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)  # FIX: newer NLTK requires punkt_tab
except Exception:
    pass

# Ignore Warnings
import warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ***************** FLASK *****************************
app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'stock-prediction-secret-key-2024')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# To control caching so as to save and retrieve plot figs on client side
@app.after_request
def add_header(response):
    response.headers['Pragma'] = 'no-cache'
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Expires'] = '0'
    return response


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'timestamp': datetime.now().isoformat()})


@app.route('/api/autocomplete')
def autocomplete():
    """FIX/NEW: API endpoint for stock symbol autocomplete"""
    query = request.args.get('q', '').strip().upper()
    if not query or len(query) < 1:
        return jsonify([])
    try:
        stock_ticker_map = pd.read_csv('Yahoo-Finance-Ticker-Symbols.csv')
        # Filter by ticker or name
        mask = (
            stock_ticker_map['Ticker'].str.upper().str.startswith(query) |
            stock_ticker_map['Name'].str.upper().str.startswith(query)
        )
        results = stock_ticker_map[mask].head(10)
        suggestions = [
            {'ticker': row['Ticker'], 'name': row['Name']}
            for _, row in results.iterrows()
        ]
        return jsonify(suggestions)
    except Exception as e:
        logger.error(f"Autocomplete error: {e}")
        return jsonify([])


@app.route('/insertintotable', methods=['POST'])
def insertintotable():
    nm = request.form['nm'].strip().upper()  # FIX: normalize input to uppercase

    if not nm:
        return render_template('index.html', not_found=True)

    # **************** FUNCTIONS TO FETCH DATA ***************************
    def get_historical(quote):
        end = datetime.now()
        start = datetime(end.year - 2, end.month, end.day)
        # FIX: yfinance API changed - use multi_level_index=False and progress=False
        data = yf.download(quote, start=start, end=end, progress=False, auto_adjust=True)
        # FIX: newer yfinance returns MultiIndex columns - flatten them
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        df = pd.DataFrame(data=data)
        df.reset_index(inplace=True)
        # FIX: 'Date' column may be a DatetimeIndex; convert to string
        df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
        # FIX: rename 'Adj Close' if not present (auto_adjust removes it)
        if 'Adj Close' not in df.columns and 'Close' in df.columns:
            df['Adj Close'] = df['Close']
        df.to_csv(f'{quote}.csv', index=False)
        return df.empty

    # ******************** ARIMA SECTION ********************
    def ARIMA_ALGO(df):
        uniqueVals = df["Code"].unique()
        df = df.set_index("Code")

        def parser(x):
            return datetime.strptime(x, '%Y-%m-%d')

        def arima_model(train, test):
            history = [x for x in train]
            predictions = []
            for t in range(len(test)):
                model = ARIMA(history, order=(6, 1, 0))
                model_fit = model.fit()
                output = model_fit.forecast()
                yhat = output[0]
                predictions.append(yhat)
                history.append(test[t])
            return predictions

        for company in uniqueVals[:1]:  # FIX: only process first (current) company
            data = (df.loc[company, :]).reset_index()
            data['Price'] = data['Close']
            Quantity_date = data[['Price', 'Date']].copy()
            Quantity_date.index = Quantity_date['Date'].map(lambda x: parser(x))
            Quantity_date['Price'] = Quantity_date['Price'].map(lambda x: float(x))
            Quantity_date = Quantity_date.fillna(method='bfill')  # FIX: explicit method
            Quantity_date = Quantity_date.drop(['Date'], axis=1)

            fig = plt.figure(figsize=(7.2, 4.8), dpi=65)
            plt.plot(Quantity_date)
            plt.title(f'{quote} Price Trend')
            plt.xlabel('Date')
            plt.ylabel('Price')
            plt.tight_layout()
            plt.savefig('static/Trends.png')
            plt.close(fig)

            quantity = Quantity_date.values
            size = int(len(quantity) * 0.80)
            train, test = quantity[0:size], quantity[size:len(quantity)]

            # FIX: guard against empty test set
            if len(test) == 0:
                raise ValueError("Not enough data for ARIMA test split")

            predictions = arima_model(train, test)

            fig = plt.figure(figsize=(7.2, 4.8), dpi=65)
            plt.plot(test, label='Actual Price')
            plt.plot(predictions, label='Predicted Price')
            plt.legend(loc=4)
            plt.title(f'{quote} ARIMA Predictions')
            plt.xlabel('Days')
            plt.ylabel('Price')
            plt.tight_layout()
            plt.savefig('static/ARIMA.png')
            plt.close(fig)

            # FIX: use last prediction as tomorrow's prediction (was using -2 which is wrong)
            arima_pred = predictions[-1]
            error_arima = math.sqrt(mean_squared_error(test, predictions))
            logger.info(f"ARIMA Pred: {arima_pred:.2f}, RMSE: {error_arima:.2f}")
            return arima_pred, error_arima

    # ************* LSTM SECTION **********************
    def LSTM_ALGO(df):
        # FIX: lazy import to avoid TF loading on every request
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, LSTM
        from sklearn.preprocessing import MinMaxScaler

        dataset_train = df.iloc[0:int(0.8 * len(df)), :]
        dataset_test = df.iloc[int(0.8 * len(df)):, :]

        training_set = df.iloc[:, df.columns.get_loc('Close'):df.columns.get_loc('Close') + 1].values

        sc = MinMaxScaler(feature_range=(0, 1))
        training_set_scaled = sc.fit_transform(training_set)

        # FIX: guard against dataset smaller than window
        window = 7
        if len(training_set_scaled) <= window:
            raise ValueError("Not enough data for LSTM (need > 7 rows)")

        X_train = []
        y_train = []
        for i in range(window, len(training_set_scaled)):
            X_train.append(training_set_scaled[i - window:i, 0])
            y_train.append(training_set_scaled[i, 0])

        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_forecast = np.array(X_train[-1, 1:])
        X_forecast = np.append(X_forecast, y_train[-1])
        X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
        X_forecast = np.reshape(X_forecast, (1, X_forecast.shape[0], 1))

        # Build LSTM model
        regressor = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
            Dropout(0.1),
            LSTM(units=50, return_sequences=True),
            Dropout(0.1),
            LSTM(units=50, return_sequences=True),
            Dropout(0.1),
            LSTM(units=50),
            Dropout(0.1),
            Dense(units=1)
        ])
        regressor.compile(optimizer='adam', loss='mean_squared_error')
        regressor.fit(X_train, y_train, epochs=25, batch_size=32, verbose=0)  # FIX: verbose=0 reduces noise

        real_stock_price = dataset_test.iloc[:, df.columns.get_loc('Close'):df.columns.get_loc('Close') + 1].values

        dataset_total = pd.concat((dataset_train['Close'], dataset_test['Close']), axis=0)
        testing_set = dataset_total[len(dataset_total) - len(dataset_test) - window:].values
        testing_set = testing_set.reshape(-1, 1)
        testing_set = sc.transform(testing_set)

        X_test = []
        for i in range(window, len(testing_set)):
            X_test.append(testing_set[i - window:i, 0])
        X_test = np.array(X_test)
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

        predicted_stock_price = regressor.predict(X_test, verbose=0)
        predicted_stock_price = sc.inverse_transform(predicted_stock_price)

        fig = plt.figure(figsize=(7.2, 4.8), dpi=65)
        plt.plot(real_stock_price, label='Actual Price')
        plt.plot(predicted_stock_price, label='Predicted Price')
        plt.legend(loc=4)
        plt.title(f'{quote} LSTM Predictions')
        plt.xlabel('Days')
        plt.ylabel('Price')
        plt.tight_layout()
        plt.savefig('static/LSTM.png')
        plt.close(fig)

        error_lstm = math.sqrt(mean_squared_error(real_stock_price, predicted_stock_price))

        forecasted_stock_price = regressor.predict(X_forecast, verbose=0)
        forecasted_stock_price = sc.inverse_transform(forecasted_stock_price)
        lstm_pred = forecasted_stock_price[0, 0]

        logger.info(f"LSTM Pred: {lstm_pred:.2f}, RMSE: {error_lstm:.2f}")
        return lstm_pred, error_lstm

    # ***************** LINEAR REGRESSION SECTION ******************
    def LIN_REG_ALGO(df):
        from sklearn.preprocessing import StandardScaler

        forecast_out = int(7)
        df['Close after n days'] = df['Close'].shift(-forecast_out)
        df_new = df[['Close', 'Close after n days']]

        # FIX: guard against insufficient data
        if len(df_new) <= forecast_out:
            raise ValueError("Not enough data for Linear Regression")

        y = np.array(df_new.iloc[:-forecast_out, -1])
        y = np.reshape(y, (-1, 1))
        X = np.array(df_new.iloc[:-forecast_out, 0:-1])
        X_to_be_forecasted = np.array(df_new.iloc[-forecast_out:, 0:-1])

        X_train = X[0:int(0.8 * len(df)), :]
        X_test = X[int(0.8 * len(df)):, :]
        y_train = y[0:int(0.8 * len(df)), :]
        y_test = y[int(0.8 * len(df)):, :]

        sc = StandardScaler()
        X_train = sc.fit_transform(X_train)
        X_test = sc.transform(X_test)
        X_to_be_forecasted = sc.transform(X_to_be_forecasted)

        clf = LinearRegression(n_jobs=-1)
        clf.fit(X_train, y_train)

        y_test_pred = clf.predict(X_test)
        y_test_pred = y_test_pred * (1.04)

        fig = plt.figure(figsize=(7.2, 4.8), dpi=65)
        plt.plot(y_test, label='Actual Price')
        plt.plot(y_test_pred, label='Predicted Price')
        plt.legend(loc=4)
        plt.title(f'{quote} Linear Regression Predictions')
        plt.xlabel('Days')
        plt.ylabel('Price')
        plt.tight_layout()
        plt.savefig('static/LR.png')
        plt.close(fig)

        error_lr = math.sqrt(mean_squared_error(y_test, y_test_pred))

        forecast_set = clf.predict(X_to_be_forecasted)
        forecast_set = forecast_set * (1.04)
        mean = forecast_set.mean()
        lr_pred = forecast_set[0, 0]

        logger.info(f"LR Pred: {lr_pred:.2f}, RMSE: {error_lr:.2f}")
        return df, lr_pred, forecast_set, mean, error_lr

    # **************** SENTIMENT ANALYSIS **************************
    def retrieving_tweets_polarity(symbol):
        """
        Twitter sentiment analysis.
        NOTE: Twitter API v2 free tier does not support tweet search.
        This function is kept for reference but returns empty/neutral results.
        To enable: add valid Twitter API v2 credentials to constants.py
        """
        import tweepy
        import preprocessor as p
        import re

        if not ct.consumer_key or not ct.consumer_secret:
            return 0, [], "Twitter API not configured. Sentiment unavailable.", 0, 0, 0

        try:
            stock_ticker_map = pd.read_csv('Yahoo-Finance-Ticker-Symbols.csv')
            matches = stock_ticker_map[stock_ticker_map['Ticker'] == symbol]
            if matches.empty:
                search_symbol = symbol
            else:
                search_symbol = matches['Name'].to_list()[0][0:12]

            auth = tweepy.OAuthHandler(ct.consumer_key, ct.consumer_secret)
            auth.set_access_token(ct.access_token, ct.access_token_secret)
            user = tweepy.API(auth)

            tweets = tweepy.Cursor(
                user.search_tweets,
                q=search_symbol,
                tweet_mode='extended',
                lang='en',
                exclude_replies=True
            ).items(ct.num_of_tweets)

            tweet_list = []
            global_polarity = 0
            tw_list = []
            pos = 0
            neg = 0  # FIX: was initialized to 1 (bug!)

            for tweet in tweets:
                tw2 = tweet.full_text
                tw = tweet.full_text
                tw = p.clean(tw)
                tw = re.sub('&amp;', '&', tw)
                tw = re.sub(':', '', tw)
                tw = tw.encode('ascii', 'ignore').decode('ascii')

                blob = TextBlob(tw)
                polarity = 0
                for sentence in blob.sentences:
                    polarity += sentence.sentiment.polarity
                    if polarity > 0:
                        pos += 1
                    elif polarity < 0:
                        neg += 1
                    global_polarity += sentence.sentiment.polarity

                tw_list.append(tw2)
                tweet_list.append(Tweet(tw, polarity))

            if tweet_list:
                global_polarity = global_polarity / len(tweet_list)

            neutral = max(0, ct.num_of_tweets - pos - neg)

        except Exception as e:
            logger.warning(f"Twitter fetch failed: {e}")
            return 0, [], f"Sentiment unavailable: {str(e)[:60]}", 0, 0, 0

        labels = ['Positive', 'Negative', 'Neutral']
        sizes = [pos, neg, neutral]
        fig1, ax1 = plt.subplots(figsize=(7.2, 4.8), dpi=65)
        ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
        ax1.axis('equal')
        plt.title(f'{symbol} Tweet Sentiment')
        plt.tight_layout()
        plt.savefig('static/SA.png')
        plt.close(fig1)

        tw_pol = "Overall Positive" if global_polarity > 0 else "Overall Negative"
        return global_polarity, tw_list, tw_pol, pos, neg, neutral

    def create_neutral_sentiment_chart():
        """Generate a placeholder sentiment chart when Twitter is unavailable"""
        labels = ['Positive', 'Negative', 'Neutral']
        sizes = [0, 0, 1]  # 100% neutral
        fig1, ax1 = plt.subplots(figsize=(7.2, 4.8), dpi=65)
        ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90,
                colors=['#2ecc71', '#e74c3c', '#95a5a6'])
        ax1.axis('equal')
        plt.title('Sentiment Data Unavailable')
        plt.tight_layout()
        plt.savefig('static/SA.png')
        plt.close(fig1)

    def recommending(df, global_polarity, today_stock, mean):
        current_close = float(today_stock.iloc[-1]['Close'])
        if current_close < mean:
            if global_polarity >= 0:
                idea = "RISE"
                decision = "BUY"
            else:
                idea = "FALL"
                decision = "SELL"
        else:
            idea = "FALL"
            decision = "SELL"
        logger.info(f"Recommendation: {idea} => {decision}")
        return idea, decision

    # ************** GET DATA ***************************************
    quote = nm
    try:
        empty = get_historical(quote)
        if empty:
            logger.warning(f"No data found for symbol: {quote}")
            return render_template('index.html', not_found=True)
    except Exception as e:
        logger.error(f"Failed to fetch data for {quote}: {e}")
        return render_template('index.html', not_found=True)

    # ************** PREPROCESSING ***********************
    try:
        df = pd.read_csv(f'{quote}.csv')
        logger.info(f"Loaded {len(df)} rows for {quote}")

        if df.empty or len(df) < 30:
            return render_template('index.html', not_found=True)

        today_stock = df.iloc[-1:]
        df = df.dropna()

        # Add Code column for ARIMA
        df['Code'] = quote
        # FIX: reorder columns so Code is first
        cols = ['Code'] + [c for c in df.columns if c != 'Code']
        df = df[cols]

        arima_pred, error_arima = ARIMA_ALGO(df)
        lstm_pred, error_lstm = LSTM_ALGO(df)
        df, lr_pred, forecast_set, mean, error_lr = LIN_REG_ALGO(df)

        # Twitter sentiment (disabled by default - free API no longer supports it)
        polarity, tw_list, tw_pol, pos, neg, neutral = (
            0, [], "Twitter sentiment unavailable (API v2 free tier restriction).", 0, 0, 0
        )
        create_neutral_sentiment_chart()

        idea, decision = recommending(df, polarity, today_stock, mean)

        # FIX: safely get stock values, handling possible NaN
        def safe_val(series):
            try:
                v = series.values[0]
                return round(float(v), 2) if not pd.isna(v) else 'N/A'
            except Exception:
                return 'N/A'

        # FIX: build forecast list for template display
        forecast_list = [round(float(x), 2) for x in forecast_set.flatten()]

        today_stock = today_stock.round(2)
        return render_template(
            'results.html',
            quote=quote,
            arima_pred=round(float(arima_pred), 2),
            lstm_pred=round(float(lstm_pred), 2),
            lr_pred=round(float(lr_pred), 2),
            open_s=safe_val(today_stock['Open']),
            close_s=safe_val(today_stock['Close']),
            adj_close=safe_val(today_stock['Adj Close']),
            tw_list=tw_list[:20],  # limit to 20 tweets
            tw_pol=tw_pol,
            idea=idea,
            decision=decision,
            high_s=safe_val(today_stock['High']),
            low_s=safe_val(today_stock['Low']),
            vol=safe_val(today_stock['Volume']),
            forecast_set=forecast_set,
            forecast_list=forecast_list,  # NEW: clean list for template
            error_lr=round(float(error_lr), 2),
            error_lstm=round(float(error_lstm), 2),
            error_arima=round(float(error_arima), 2)
        )

    except Exception as e:
        logger.error(f"Prediction error for {quote}: {e}", exc_info=True)
        return render_template('index.html', error_msg=str(e), not_found=True)


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
