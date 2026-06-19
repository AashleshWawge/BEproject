import requests
import pandas as pd
import os
import time

def download_alphavantage_fundamentals(ticker="AMZN", api_key="UW2C5WW4OK7B4PI5"):
    print(f"Fetching full historical fundamentals for {ticker} via Alpha Vantage...")
    
    # 1. Fetch Statements
    statements = {
        "INCOME_STATEMENT": ["netIncome"],
        "BALANCE_SHEET": ["totalShareholderEquity", "shortLongTermDebtTotal", "commonStockSharesOutstanding"]
    }
    
    merged_df = None
    
    for func, cols in statements.items():
        print(f"  Downloading {func}...")
        url = f'https://www.alphavantage.co/query?function={func}&symbol={ticker}&apikey={api_key}'
        data = requests.get(url).json()
        
        if "quarterlyReports" not in data:
            print(f"Warning: Could not find quarterly reports for {func}.")
            continue
            
        df = pd.DataFrame(data["quarterlyReports"])
        df['fiscalDateEnding'] = pd.to_datetime(df['fiscalDateEnding'])
        
        # Keep only needed columns
        keep = ['fiscalDateEnding'] + [c for c in cols if c in df.columns]
        df = df[keep]
        
        # Convert to numeric
        for c in df.columns:
            if c != 'fiscalDateEnding':
                df[c] = pd.to_numeric(df[c], errors='coerce')
        
        if merged_df is None:
            merged_df = df
        else:
            merged_df = pd.merge(merged_df, df, on='fiscalDateEnding', how='outer')

    if merged_df is None or merged_df.empty:
        print("Error: No data retrieved. Check API key or ticker.")
        return

    # 2. Final Cleanup and Calculation
    merged_df.sort_values('fiscalDateEnding', inplace=True)
    merged_df.set_index('fiscalDateEnding', inplace=True)
    merged_df.ffill(inplace=True) # Fill gaps if one statement has more history
    
    # Map to our standard names
    df_final = pd.DataFrame(index=merged_df.index)
    df_final['net_income'] = merged_df.get('netIncome', 0)
    df_final['equity'] = merged_df.get('totalShareholderEquity', 1e6) # Avoid zero
    df_final['debt'] = merged_df.get('shortLongTermDebtTotal', 0)
    df_final['shares'] = merged_df.get('commonStockSharesOutstanding', 0)
    
    # Calculate Ratios
    df_final['ROE'] = (df_final['net_income'] / df_final['equity']).fillna(0.15)
    df_final['DebtToEquity'] = (df_final['debt'] / df_final['equity']).fillna(0.5)
    
    # Save
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    data_dir = os.path.join(BASE_DIR, "data/raw")
    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, f"{ticker}_fundamentals_historical.csv")
    df_final.to_csv(out_path)
    
    print(f"\nSUCCESS! Downloaded {len(df_final)} quarters of fundamentals.")
    print(f"Data range: {df_final.index.min().date()} to {df_final.index.max().date()}")
    print(f"Saved to: {out_path}")

if __name__ == "__main__":
    download_alphavantage_fundamentals()
