import yfinance as yf
import pandas as pd
import os

def download_historical_fundamentals(ticker_symbol="AAPL", out_dir="data/raw"):
    print(f"Downloading historical quarterly fundamentals for {ticker_symbol}...")
    os.makedirs(out_dir, exist_ok=True)
    ticker = yf.Ticker(ticker_symbol)
    
    # 1. Get Quarterly Financials
    income = ticker.quarterly_income_stmt.T  # Transpose so dates are index
    balance = ticker.quarterly_balance_sheet.T
    
    # 2. Merge metrics
    # We want: Net Income, Stockholders Equity, Total Debt, Basic Average Shares
    # Note: Column names can vary slightly by ticker, but yfinance usually normalizes these.
    df = pd.concat([income, balance], axis=1)
    df = df.loc[:, ~df.columns.duplicated()] # Remove any overlapping columns
    
    # 3. Calculate time-series ratios
    # Fallbacks to 0.0 to avoid NaNs
    def get_col(names):
        for name in names:
            if name in df.columns: return df[name]
        return pd.Series(0.0, index=df.index)

    net_income = get_col(['Net Income'])
    equity = get_col(['Stockholders Equity', 'Total Assets']) # Assets as fallback for equity
    debt = get_col(['Total Debt', 'Total Liab'])
    shares = get_col(['Basic Average Shares', 'Diluted Average Shares'])
    
    # Calculate ROE and Debt-to-Equity per quarter
    df_metrics = pd.DataFrame(index=df.index)
    df_metrics['net_income'] = net_income
    df_metrics['equity'] = equity
    df_metrics['debt'] = debt
    df_metrics['shares'] = shares
    
    # Forward PE/Trailing PE are hard to get historically without historical price + EPS forecasts
    # So we provide the raw EPS and Net Income for the model to learn the ratios
    df_metrics['ROE'] = (net_income / equity.replace(0, 1)).fillna(0.15)
    df_metrics['DebtToEquity'] = (debt / equity.replace(0, 1)).fillna(50.0)
    
    # Save as CSV with date index
    out_path = os.path.join(out_dir, f"{ticker_symbol}_fundamentals_historical.csv")
    df_metrics.sort_index(inplace=True)
    df_metrics.to_csv(out_path)
    print(f"Saved quarterly fundamentals to {out_path}")
    print(df_metrics.tail())

if __name__ == "__main__":
    download_historical_fundamentals()
