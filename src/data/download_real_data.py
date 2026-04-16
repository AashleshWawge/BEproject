import yfinance as yf
import pandas as pd
import numpy as np
import os

def calculate_technical_indicators(df):
    """
    Calculates essential technical indicators required by the architecture:
    - 50-day Simple Moving Average (SMA)
    - Relative Strength Index (RSI)
    - Moving Average Convergence Divergence (MACD)
    """
    # 50-day SMA
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # RSI (14-day)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI_14'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # Bollinger Bands (20-day SMA, 2 standard deviations)
    bb_sma = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_upper'] = bb_sma + (bb_std * 2)
    df['BB_lower'] = bb_sma - (bb_std * 2)
    
    # Average True Range (ATR)
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    
    return df

def fetch_yfinance_data(ticker_symbol="AAPL", start_date="2014-01-01", end_date="2026-04-16"):
    print(f"Fetching data for {ticker_symbol} from {start_date} to {end_date}...")
    
    # 1. Fetch OHLCV Data
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(start=start_date, end=end_date)
    
    if df.empty:
        print("No data fetched. Check ticker symbol or dates.")
        return None
        
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    
    # 1.5 Fetch SPY (Macro Market Data)
    print("Fetching SPY (S&P 500) data for macro market awareness...")
    spy_ticker = yf.Ticker("SPY")
    spy_df = spy_ticker.history(start=start_date, end=end_date)
    if not spy_df.empty:
        df['SPY_Return'] = spy_df['Close'].pct_change()
        # Fill the first NaN row with 0
        df['SPY_Return'] = df['SPY_Return'].fillna(0)
    else:
        df['SPY_Return'] = 0.0
    
    # 2. Add Technical Indicators
    print("Calculating technical indicators...")
    df = calculate_technical_indicators(df)
    
    # Drop rows with NaN values created by rolling windows (e.g. first 50 days for SMA)
    df.dropna(inplace=True)
    
    # 3. Create dummy regime labels for demonstration (since real regime needs a pre-trained labeler)
    # Simple rule-based regime: Bull if Close > SMA_50, Bear if < SMA_50
    df['Regime'] = np.where(df['Close'] > df['SMA_50'], 2, 0) # 2=Bull, 0=Bear, missing sideways for simplicity
    
    # 4. Save to CSV
    os.makedirs('data/raw', exist_ok=True)
    filepath = f"data/raw/{ticker_symbol}_historical.csv"
    df.to_csv(filepath)
    print(f"Saved {len(df)} days of historical price data to {filepath}")
    
    # 5. Fetch Basic Fundamentals
    print("\nFetching latest fundamentals (Note: yfinance only provides current snapshot for most fundamentals, not historical time series):")
    info = ticker.info
    fundamentals = {
        'Market Cap': info.get('marketCap', 'N/A'),
        'Trailing P/E': info.get('trailingPE', 'N/A'),
        'Forward P/E': info.get('forwardPE', 'N/A'),
        'Debt to Equity': info.get('debtToEquity', 'N/A'),
        'Return on Equity': info.get('returnOnEquity', 'N/A'),
        'Sector': info.get('sector', 'N/A')
    }
    
    for key, val in fundamentals.items():
        print(f"{key}: {val}")
        
    return df

if __name__ == "__main__":
    # Fetching up to current day so inference matches the latest news dataset
    fetch_yfinance_data(ticker_symbol="AAPL", start_date="2014-01-01", end_date="2026-04-16")
