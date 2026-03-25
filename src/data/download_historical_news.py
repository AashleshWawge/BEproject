"""
A+ Enhancement: Historical News Downloader (Placeholder)

Currently, the `download_real_data.py` script uses Yahoo Finance `ticker.news` 
which only provides the latest ~50 headlines. This means FinBERT sits idle 
for 95% of the 10-year dataset!

To properly utilize FinBERT over 10 years, you need to download a bulk dataset 
of historical financial news.

Option 1: Alpaca News API (Free Tier exists)
Option 2: MarketAux or EODHD APIs
Option 3: Kaggle "Financial News Dataset" (Download CSV directly)

How to use this script (if using an API like Alpaca):
1. Sign up for a free API key at alpaca.markets
2. pip install alpaca-trade-api
3. Uncomment and modify the code below.
"""

import pandas as pd
import os
import datetime

# --- ALPACA EXAMPLE CODE ---
# from alpaca_trade_api.rest import REST, TimeFrame
# 
# API_KEY = "YOUR_API_KEY"
# SECRET_KEY = "YOUR_SECRET_KEY"
# 
# api = REST(API_KEY, SECRET_KEY, base_url="https://paper-api.alpaca.markets")
# 
# def fetch_historical_news(ticker="AAPL", start_date="2014-01-01", end_date="2024-01-01"):
#     print(f"Fetching historical news for {ticker}...")
#     news = api.get_news(symbol=ticker, start=start_date, end=end_date, limit=10000)
#     
#     headlines = []
#     dates = []
#     
#     for n in news:
#         headlines.append(n.headline)
#         dates.append(n.created_at.date())
#         
#     df = pd.DataFrame({'date': dates, 'headline': headlines})
#     
#     # Keep only the first headline per day to avoid overloading FinBERT
#     df = df.drop_duplicates(subset=['date'], keep='first')
#     
#     # Save to CSV
#     os.makedirs('data/raw', exist_ok=True)
#     df.to_csv(f'data/raw/{ticker}_sentiment.csv', index=False)
#     print(f"Saved {len(df)} historical headlines to CSV.")

if __name__ == "__main__":
    print("This is a placeholder script. Please see the comments inside to set up historical news downloading!")
    print("Once you download a massive news dataset and save it to data/raw/AAPL_sentiment.csv, FinBERT will awaken!")
