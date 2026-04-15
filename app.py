import os
import yfinance as yf
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from scipy.optimize import minimize
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

def compute_rsi(data, window=14):
    diff = data.diff(1).dropna()
    gain = 0 * diff
    loss = 0 * diff
    gain[diff > 0] = diff[diff > 0]
    loss[diff < 0] = -diff[diff < 0]
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def compute_macd(data, fast=12, slow=26, signal=9):
    exp1 = data.ewm(span=fast, adjust=False).mean()
    exp2 = data.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd, signal_line

def prepare_data(ticker, lookback_years=5):
    stock = yf.Ticker(ticker)
    df = stock.history(period=f"{lookback_years}y")
    if df.empty:
        return None
    
    # Feature engineering
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['RSI'] = compute_rsi(df['Close'])
    macd, macd_signal = compute_macd(df['Close'])
    df['MACD'] = macd
    df['MACD_Signal'] = macd_signal
    
    # Daily Returns
    df['Return'] = df['Close'].pct_change()
    
    # Target: Will the stock go up in the next 20 days (approx 1 month)?
    # Shift returns backward to create the labels
    df['Future_Return_20d'] = df['Close'].pct_change(periods=20).shift(-20)
    df['Target'] = (df['Future_Return_20d'] > 0).astype(int)
    
    df.dropna(inplace=True)
    return df

def train_and_predict(df):
    features = ['SMA_20', 'SMA_50', 'RSI', 'MACD', 'MACD_Signal', 'Return']
    X = df[features]
    y = df['Target']
    
    # Train-test split (chronological)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # Train LightGBM
    lgbm = lgb.LGBMClassifier(n_estimators=100, random_state=42)
    lgbm.fit(X_train, y_train)
    
    # Get predictions on the most recent data point
    latest_data = X.iloc[-1:]
    rf_prob = rf.predict_proba(latest_data)[0][1]
    lgbm_prob = lgbm.predict_proba(latest_data)[0][1]
    
    # Ensemble probability (simple average)
    ensemble_prob = (rf_prob + lgbm_prob) / 2
    return ensemble_prob

def get_historical_prices(tickers, years=5):
    prices = pd.DataFrame()
    for t in tickers:
        stock = yf.Ticker(t)
        df = stock.history(period=f"{years}y")
        if not df.empty:
            prices[t] = df['Close']
    return prices

@app.route('/api/optimize', methods=['POST'])
def optimize_portfolio():
    data = request.json
    tickers = data.get('tickers', ['AAPL', 'MSFT', 'TSLA', 'GOOGL'])
    lookback = int(data.get('lookback_years', 5))
    max_risk = data.get('max_risk', None)
    
    if max_risk is not None and str(max_risk).strip() != '':
        max_risk = float(max_risk) / 100.0 # Convert percentage to decimal
    else:
        max_risk = None
    
    if not tickers:
        return jsonify({'error': 'No tickers provided'}), 400

    predictions = {}
    valid_tickers = []
    
    # Run ML Pipeline for each ticker
    for ticker in tickers:
        try:
            df = prepare_data(ticker, lookback)
            if df is not None and len(df) > 100: # Need enough data to train
                prob = train_and_predict(df)
                predictions[ticker] = prob
                valid_tickers.append(ticker)
        except Exception as e:
            print(f"Error processing {ticker}: {str(e)}")
            
    if not valid_tickers:
        return jsonify({'error': 'Failed to fetch data for any tickers.'}), 400

    # Obtain Historical Prices to calculate covariance matrix
    prices = get_historical_prices(valid_tickers, lookback)
    daily_returns = prices.pct_change().dropna()
    cov_matrix = daily_returns.cov() * 252 # Annualized covariance matrix
    
    # Expected returns proxies (using our ML probabilities)
    # Scale probabilities roughly to annualized return expectations
    expected_returns_proxy = np.array([predictions[t] for t in valid_tickers]) * 0.20 # Assume 20% max return for probability 1.0
    
    # Optimization: Maximize Sharpe Ratio
    num_assets = len(valid_tickers)
    
    def portfolio_performance(weights, expected_returns, cov_matrix):
        returns = np.sum(expected_returns * weights)
        std_dev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return returns, std_dev
        
    def objective_function(weights, expected_returns, cov_matrix, risk_free_rate=0.02):
        p_ret, p_std = portfolio_performance(weights, expected_returns, cov_matrix)
        # We want to maximize sharpe ratio, so minimize negative sharpe
        return -(p_ret - risk_free_rate) / p_std
        
    def target_risk_constraint(weights, expected_returns, cov_matrix):
        _, p_std = portfolio_performance(weights, expected_returns, cov_matrix)
        return max_risk - p_std
        
    if max_risk:
        constraints = (
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
            {'type': 'ineq', 'fun': lambda x: target_risk_constraint(x, expected_returns_proxy, cov_matrix)}
        )
    else:
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        
    bounds = tuple((0, 1) for _ in range(num_assets))
    initial_guess = num_assets * [1. / num_assets]
    
    result = minimize(objective_function, initial_guess, args=(expected_returns_proxy, cov_matrix),
                      method='SLSQP', bounds=bounds, constraints=constraints)
                      
    optimized_weights = result.x
    
    # Clean up output
    weights_dict = {valid_tickers[i]: round(optimized_weights[i], 4) for i in range(num_assets)}
    pred_dict = {valid_tickers[i]: round(predictions[valid_tickers[i]], 4) for i in range(num_assets)}
    
    # Format historical prices for chart
    # Downsample to weekly or monthly to avoid huge payload
    monthly_prices = prices.resample('ME').last()
    
    # Normalize to 100 for easy comparison on a chart
    normalized_prices = (monthly_prices / monthly_prices.iloc[0]) * 100
    
    # Create the optimized portfolio historical line
    normalized_prices['Optimized_Portfolio'] = 0
    for tick in valid_tickers:
        normalized_prices['Optimized_Portfolio'] += normalized_prices[tick] * weights_dict[tick]
        
    chart_data = []
    for date, row in normalized_prices.iterrows():
        entry = {'date': date.strftime('%Y-%m-%d')}
        for col in normalized_prices.columns:
            entry[col] = round(row[col], 2)
        chart_data.append(entry)

    return jsonify({
        'weights': weights_dict,
        'predictions': pred_dict,
        'chartData': chart_data
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
