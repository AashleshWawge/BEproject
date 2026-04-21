import pandas as pd
import requests
import os
import time

API_KEY = "PKVLGQLC6XJ5HNOKIZQDMFZTD3"
SECRET_KEY = "A17fryeJxcgg6krrxEd6mD2rH4qPnyiwNSHkPeQ6szjM"

def fetch_historical_news(ticker="TSLA", start_date="2015-01-01", end_date="2024-01-01"):
    print(f"Fetching historical news for {ticker} from Alpaca API...")
    url = "https://data.alpaca.markets/v1beta1/news"
    
    headers = {
        "accept": "application/json",
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": SECRET_KEY
    }
    
    articles = []
    page_token = None
    
    while True:
        params = {
            "start": f"{start_date}T00:00:00Z",
            "end": f"{end_date}T00:00:00Z",
            "symbols": ticker,
            "limit": 50,
            "sort": "DESC"
        }
        if page_token:
            params["page_token"] = page_token
            
        try:
            response = requests.get(url, headers=headers, params=params)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.HTTPError as err:
            print(f"\nHTTP error: {err}")
            print(f"Response: {response.text}")
            break
        except Exception as e:
            print(f"\nError fetching data: {e}")
            break
            
        news_items = data.get("news", [])
        if not news_items:
            break
            
        for item in news_items:
            # Extract only the YYYY-MM-DD part from '2024-01-03T12:00:00Z'
            date_str = item.get("created_at", "").split("T")[0]
            headline = item.get("headline", "")
            if date_str and headline:
                articles.append({"date": date_str, "headline": headline})
                
        page_token = data.get("next_page_token")
        print(f"Fetched {len(articles)} articles so far...", end="\r")
        
        if len(articles) >= 10000:
            print("\nReached 10000 articles. Stopping early as requested.")
            break
            
        if not page_token:
            break
            
        # Adding a small delay to comply with Alpaca free tier rate limits
        time.sleep(0.2)
        
    print(f"\nFinished fetching. Total articles: {len(articles)}")
    
    if articles:
        df = pd.DataFrame(articles)
        # Drop duplicates for the same day (keep the latest since we sorted by DESC)
        df = df.drop_duplicates(subset=["date"], keep="first")
        
        os.makedirs("data/raw", exist_ok=True)
        out_path = f"data/raw/{ticker}_sentiment.csv"
        
        # If we already have older data, append it and sort
        if os.path.exists(out_path):
            print("Found existing sentiment dataset. Appending new data...")
            old_df = pd.read_csv(out_path)
            df = pd.concat([old_df, df])
            
        # Sort chronologically and drop overall duplicates
        df = df.drop_duplicates(subset=["date"], keep="last")
        df = df.sort_values("date").reset_index(drop=True)
        
        df.to_csv(out_path, index=False)
        print(f"Dataset now contains {len(df)} contiguous daily headlines in {out_path}")
    else:
        print("No articles found.")

if __name__ == "__main__":
    # Fetching the full historical block for TSLA for the new model
    fetch_historical_news("TSLA", "2015-01-01", "2026-04-16")
