"""
Phase 2 supplement — saves a JSON snapshot of yfinance fundamentals to disk.
Run once: python src/data/download_fundamentals.py
"""
import yfinance as yf
import json
import os


def save_fundamentals(ticker_symbol: str = "AAPL", out_dir: str = "data/raw"):
    os.makedirs(out_dir, exist_ok=True)
    ticker = yf.Ticker(ticker_symbol)
    info = ticker.info

    # Fields needed by RealFinancialDataset
    keys = ['marketCap', 'trailingPE', 'forwardPE', 'debtToEquity', 'returnOnEquity', 'sector']
    snapshot = {k: info.get(k, None) for k in keys}

    out_path = os.path.join(out_dir, f"{ticker_symbol}_fundamentals.json")
    with open(out_path, 'w') as f:
        json.dump(snapshot, f, indent=2)

    print(f"Saved fundamentals snapshot to {out_path}:")
    for k, v in snapshot.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    save_fundamentals()
