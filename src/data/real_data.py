import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


class RealFinancialDataset(Dataset):
    """
    Full Phase 1+2+3 PyTorch Dataset using REAL data for all three modalities.

    For each sample at time `t` it provides:

    Phase 1 — Price & Technicals (TCN input):
        price_seq  : sliding window of seq_len days × 9 features (OHLCV + SMA_50 + RSI_14 + MACD + Signal_Line)
        sma_feat   : normalised SMA_50 at time t, shape (1,)

    Phase 2 — Fundamentals (MLP input):
        fund_num   : 5 continuous fundamentals (Market Cap, TrailingPE, ForwardPE, DebtToEquity, ROE), shape (5,)
        fund_cat   : 1 sector embedding index, shape (1,), dtype int64
        NOTE: yfinance gives a current snapshot; we reuse it across all time steps as a
              "slow-changing" signal which is acceptable for a BE project scope.

    Phase 3 — Sentiment (FinBERT input):
        sentiment_text : The most recent news headline on or before date t.
                         Falls back to a neutral placeholder if no headline is found.

    Labels:
        label  : 3-class next-day price direction
                 0 = Down  (return < -threshold)
                 1 = Neutral
                 2 = Up    (return >  threshold)
        regime : 0 = Bear, 1 = Sideways, 2 = Bull (rule-based from CSV)
    """

    # Map sector names to integer IDs
    SECTOR_MAP = {
        "Technology": 0, "Healthcare": 1, "Financial Services": 2,
        "Consumer Cyclical": 3, "Communication Services": 4,
        "Industrials": 5, "Consumer Defensive": 6, "Energy": 7,
        "Utilities": 8, "Real Estate": 9, "Basic Materials": 10,
        "Unknown": 11
    }
    NUM_SECTORS = 12

    def __init__(
        self,
        csv_path: str = "data/raw/AAPL_historical.csv",
        fundamentals_path: str = "data/raw/AAPL_fundamentals_historical.csv",
        sentiment_path: str = "data/raw/AAPL_sentiment.csv",
        seq_len: int = 30,
        train_split: float = 0.8,
    ):
        super().__init__()
        self.seq_len = seq_len

        # ── Load Data ───────────────────────────────────────────────────────
        df = pd.read_csv(csv_path, index_col=0)
        # Convert index to datetime and remove timezone info to ensure compatibility
        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
        df.sort_index(inplace=True)
        
        # Load Fundamentals (Fix B1: Time-series alignment)
        fund_df = pd.read_csv(fundamentals_path, index_col=0)
        # Convert index to datetime and remove timezone info
        fund_df.index = pd.to_datetime(fund_df.index, utc=True).tz_localize(None)
        fund_df.sort_index(inplace=True)
        
        # Merge Fundamentals into Price DF using forward-fill (merge_asof)
        # This ensures every day t uses the LATEST available quarterly report at that time.
        df = pd.merge_asof(df, fund_df, left_index=True, right_index=True, direction='backward')
        
        price_feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume',
                               'SMA_50', 'RSI_14', 'MACD', 'Signal_Line',
                               'BB_upper', 'BB_lower', 'ATR', 'SPY_Return',
                               'VIX_Close', 'Log_Return']
        price_feature_cols = [c for c in price_feature_cols if c in df.columns]
        
        # Fundamental features from CSV (Flexible matching)
        possible_fund_cols = ['net_income', 'equity', 'debt', 'shares', 'ROE', 'DebtToEquity']
        fund_feature_cols = []
        for pc in possible_fund_cols:
            # Match case-insensitively
            match = [c for c in df.columns if c.lower() == pc.lower()]
            if match:
                fund_feature_cols.append(match[0])
        
        # Ensure we have at least some features
        if not price_feature_cols:
            raise ValueError(f"No price features found in {csv_path}. Check column names.")

        # Fill gaps and drop only truly empty rows
        df[price_feature_cols + fund_feature_cols] = df[price_feature_cols + fund_feature_cols].ffill().bfill()
        df.dropna(subset=price_feature_cols, inplace=True) # Price is mandatory
        df.reset_index(drop=True, inplace=True)

        # ── Data Split (Fix B2/B3: Prevent leakage) ─────────────────────────
        # We must fit the scaler and calculate thresholds ONLY on training data.
        n = len(df)
        train_end_idx = int(n * train_split)
        
        # ── Scaling (Fix B2) ────────────────────────────────────────────────
        scaler = StandardScaler()
        scaler.fit(df.loc[:train_end_idx, price_feature_cols].values)
        price_array = scaler.transform(df[price_feature_cols].values).astype(np.float32)
        self.price_scaler = scaler

        # ── Fundamental Scaling ─────────────────────────────────────────────
        fund_scaler = StandardScaler()
        fund_scaler.fit(df.loc[:train_end_idx, fund_feature_cols].values)
        fund_array = fund_scaler.transform(df[fund_feature_cols].values).astype(np.float32)
        self.fund_scaler = fund_scaler

        sma_col_idx = price_feature_cols.index('SMA_50') if 'SMA_50' in price_feature_cols else 0
        sma_array = price_array[:, sma_col_idx: sma_col_idx + 1]

        close_prices = df['Close'].values
        dates = df.index if hasattr(df.index, 'date') else pd.to_datetime(df.index)
        regime_labels = df['Regime'].values if 'Regime' in df.columns else np.ones(len(df), dtype=int)

        # ── Sentiment ───────────────────────────────────────────────────────
        self.date_to_headline = self._load_sentiment(sentiment_path)
        self.sorted_sentiment_dates = sorted(self.date_to_headline.keys()) # For fast lookup (Fix B10)

        # ── Labels (Fix B3: Thresholds from training only) ──────────────────
        all_rets = []
        for i in range(seq_len, n - 1):
            ret = (close_prices[i + 1] - close_prices[i]) / (close_prices[i] + 1e-8)
            all_rets.append(ret)
            
        train_rets = all_rets[:train_end_idx - seq_len]
        lower_bound = np.percentile(train_rets, 33.33)
        upper_bound = np.percentile(train_rets, 66.66)
        print(f"[RealFinancialDataset] Thresholds (from train): Down < {lower_bound:.4%}, Up > {upper_bound:.4%}")

        # ── Build Samples ───────────────────────────────────────────────────
        self.price_seqs      = []
        self.sma_feats       = []
        self.fund_nums       = []
        self.fund_cats       = []
        self.sentiment_texts = []
        self.labels          = []
        self.regimes         = []

        # Dummy sector ID (remains constant for this ticker)
        sector_id = 0 # Technology for AAPL

        for i in range(seq_len, n - 1):
            self.price_seqs.append(price_array[i - seq_len + 1: i + 1])
            self.sma_feats.append(sma_array[i])
            self.fund_nums.append(fund_array[i]) # Fix B1: Now time-varying
            self.fund_cats.append(sector_id)
            
            # Fast sentiment lookup (Fix B10)
            current_date = dates[i]
            if hasattr(current_date, 'date'): current_date = current_date.date()
            
            # Safe headline lookup
            headline = self._get_closest_headline(current_date)
            if not headline or str(headline) == 'nan':
                headline = "Market remains stable with standard trading activity." # Neutral placeholder
            self.sentiment_texts.append(headline)
            
            ret = (close_prices[i + 1] - close_prices[i]) / (close_prices[i] + 1e-8)
            lbl = 2 if ret > upper_bound else (0 if ret <= lower_bound else 1)
            self.labels.append(lbl)
            self.regimes.append(int(regime_labels[i]))

        self.price_seqs = np.stack(self.price_seqs).astype(np.float32)
        self.sma_feats  = np.stack(self.sma_feats).astype(np.float32)
        self.fund_nums  = np.stack(self.fund_nums).astype(np.float32)
        self.labels     = np.array(self.labels, dtype=np.int64)
        self.regimes    = np.array(self.regimes, dtype=np.int64)
        self.sector_id  = sector_id

        print(f"[RealFinancialDataset] {len(self.labels)} samples | price_dim={len(price_feature_cols)} | fund_dim={len(fund_feature_cols)}")

    def _load_sentiment(self, path: str) -> dict:
        if not os.path.exists(path): return {}
        df = pd.read_csv(path, parse_dates=['date'])
        return {row['date'].date() if hasattr(row['date'], 'date') else row['date']: str(row['headline']) for _, row in df.iterrows()}

    def _get_closest_headline(self, target_date) -> str:
        if not self.date_to_headline: return "No financial news available."
        from bisect import bisect_right
        idx = bisect_right(self.sorted_sentiment_dates, target_date) - 1
        if idx < 0: return "No financial news available."
        return self.date_to_headline[self.sorted_sentiment_dates[idx]]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'price_seq':      torch.tensor(self.price_seqs[idx], dtype=torch.float32),
            'sma_feat':       torch.tensor(self.sma_feats[idx],  dtype=torch.float32),
            'fund_num':       torch.tensor(self.fund_nums[idx],  dtype=torch.float32),
            'fund_cat':       torch.tensor([self.sector_id],     dtype=torch.long),
            'sentiment_text': self.sentiment_texts[idx],
            'label':          torch.tensor(self.labels[idx],     dtype=torch.long),
            'regime':         torch.tensor(self.regimes[idx],    dtype=torch.long),
        }

def real_collate_fn(batch):
    return {
        'price_seq':       torch.stack([b['price_seq']  for b in batch]),
        'sma_feat':        torch.stack([b['sma_feat']   for b in batch]),
        'fund_num':        torch.stack([b['fund_num']   for b in batch]),
        'fund_cat':        torch.stack([b['fund_cat']   for b in batch]),
        'labels':          torch.stack([b['label']      for b in batch]),
        'regimes':         torch.stack([b['regime']     for b in batch]),
        'sentiment_texts': [b['sentiment_text']         for b in batch],
    }

def get_real_dataloaders(
    csv_path: str = "data/raw/AAPL_historical.csv",
    fundamentals_path: str = "data/raw/AAPL_fundamentals_historical.csv",
    sentiment_path: str = "data/raw/AAPL_sentiment.csv",
    seq_len: int = 30,
    batch_size: int = 16,
    train_split: float = 0.8,
):
    dataset = RealFinancialDataset(csv_path, fundamentals_path, sentiment_path, seq_len, train_split)
    n = len(dataset)
    train_size = int(n * train_split)
    train_dataset = torch.utils.data.Subset(dataset, range(0, train_size))
    val_dataset   = torch.utils.data.Subset(dataset, range(train_size, n))

    train_labels = [dataset.labels[i] for i in train_dataset.indices]
    counts = np.bincount(train_labels, minlength=3)
    print(f"[DataLoader] Train classes: Down={counts[0]}, Neutral={counts[1]}, Up={counts[2]}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=real_collate_fn)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=real_collate_fn) # Fix B11

    return train_loader, val_loader