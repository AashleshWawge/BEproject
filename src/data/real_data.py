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
        fundamentals_path: str = "data/raw/AAPL_fundamentals.json",
        sentiment_path: str = "data/raw/AAPL_sentiment.csv",
        seq_len: int = 30,
        label_threshold: float = 0.003,
    ):
        super().__init__()
        self.seq_len = seq_len

        # ── Phase 1: Load & clean price CSV ─────────────────────────────────
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        df.sort_index(inplace=True)

        price_feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume',
                               'SMA_50', 'RSI_14', 'MACD', 'Signal_Line',
                               'BB_upper', 'BB_lower', 'ATR', 'SPY_Return']
        price_feature_cols = [c for c in price_feature_cols if c in df.columns]

        df[price_feature_cols] = df[price_feature_cols].ffill()
        df.dropna(subset=price_feature_cols, inplace=True)
        df.reset_index(drop=True, inplace=True)

        scaler = StandardScaler()
        price_array = scaler.fit_transform(df[price_feature_cols].values).astype(np.float32)

        sma_col_idx = price_feature_cols.index('SMA_50') if 'SMA_50' in price_feature_cols else 0
        sma_array = price_array[:, sma_col_idx: sma_col_idx + 1]

        close_prices = df['Close'].values
        dates = df.index if hasattr(df.index, 'date') else pd.to_datetime(df.index)
        regime_labels = df['Regime'].values if 'Regime' in df.columns else np.ones(len(df), dtype=int)

        # ── Phase 2: Load Fundamentals ────────────────────────────────────────
        fund_tensor, sector_id = self._load_fundamentals(fundamentals_path)

        # ── Phase 3: Load Date-Aligned Sentiment ─────────────────────────────
        date_to_headline = self._load_sentiment(sentiment_path)

        # ── Build Sliding Windows ────────────────────────────────────────────
        self.price_seqs      = []
        self.sma_feats       = []
        self.fund_nums       = []
        self.fund_cats       = []
        self.sentiment_texts = []
        self.labels          = []
        self.regimes         = []

        n = len(df)
        
        all_rets = []
        for i in range(seq_len, n - 1):
            ret = (close_prices[i + 1] - close_prices[i]) / (close_prices[i] + 1e-8)
            all_rets.append(ret)
            
        lower_bound = np.percentile(all_rets, 33.33)
        upper_bound = np.percentile(all_rets, 66.66)
        print(f"[RealFinancialDataset] Balanced Dynamic Thresholds: Down < {lower_bound:.4%}, Up > {upper_bound:.4%}")
        for i in range(seq_len, n - 1):
            window = price_array[i - seq_len: i]
            sma_at_t = sma_array[i]

            # Next-day return → label
            ret = (close_prices[i + 1] - close_prices[i]) / (close_prices[i] + 1e-8)
            lbl = 2 if ret > upper_bound else (0 if ret <= lower_bound else 1)

            # Sentiment: find most recent headline on or before date i
            current_date = dates[i]
            if hasattr(current_date, 'date'):
                current_date = current_date.date()
            headline = self._get_closest_headline(date_to_headline, current_date)

            self.price_seqs.append(window)
            self.sma_feats.append(sma_at_t)
            self.fund_nums.append(fund_tensor)
            self.fund_cats.append(sector_id)
            self.sentiment_texts.append(headline)
            self.labels.append(lbl)
            self.regimes.append(int(regime_labels[i]))

        self.price_seqs = np.stack(self.price_seqs).astype(np.float32)
        self.sma_feats  = np.stack(self.sma_feats).astype(np.float32)
        self.fund_nums  = np.stack(self.fund_nums).astype(np.float32)
        self.labels     = np.array(self.labels, dtype=np.int64)
        self.regimes    = np.array(self.regimes, dtype=np.int64)
        self.sector_id  = sector_id

        print(f"[RealFinancialDataset] {len(self.labels)} samples | "
              f"price_feats={len(price_feature_cols)} | seq_len={seq_len} | "
              f"fund_num_dim={fund_tensor.shape[0]} | sector_id={sector_id}")

    # ── Private helpers ──────────────────────────────────────────────────────

    def _load_fundamentals(self, path: str):
        """Loads fundamentals from the JSON snapshot saved by download_real_data.py."""
        defaults = [0.0, 0.0, 0.0, 0.0, 0.0]
        sector_id = 11  # "Unknown" fallback

        if not os.path.exists(path):
            print(f"[Fundamentals] WARNING: {path} not found. Using zeros.")
            return np.array(defaults, dtype=np.float32), sector_id

        with open(path, 'r') as f:
            info = json.load(f)

        def safe(key, fallback=0.0):
            v = info.get(key, fallback)
            return float(v) if v is not None and v != 'N/A' else fallback

        market_cap   = safe('marketCap', 0.0) / 1e12   # Normalise to trillions
        trailing_pe  = safe('trailingPE', 20.0)
        forward_pe   = safe('forwardPE', 20.0)
        debt_equity  = safe('debtToEquity', 50.0)
        roe          = safe('returnOnEquity', 0.15)

        fund_vec = np.array([market_cap, trailing_pe, forward_pe, debt_equity, roe], dtype=np.float32)

        sector_name = info.get('sector', 'Unknown')
        sector_id   = self.SECTOR_MAP.get(sector_name, 11)

        return fund_vec, sector_id

    def _load_sentiment(self, path: str) -> dict:
        """Returns {date: headline_str} dict from sentiment CSV."""
        if not os.path.exists(path):
            print(f"[Sentiment] WARNING: {path} not found. All samples will use a neutral placeholder.")
            return {}

        df = pd.read_csv(path, parse_dates=['date'])
        date_to_headline = {}
        for _, row in df.iterrows():
            d = row['date'].date() if hasattr(row['date'], 'date') else row['date']
            date_to_headline[d] = str(row['headline'])
        return date_to_headline

    def _get_closest_headline(self, date_to_headline: dict, target_date) -> str:
        if not date_to_headline:
            return "No financial news available."
        past_dates = [d for d in date_to_headline if d <= target_date]
        if not past_dates:
            return "No financial news available."
        closest = max(past_dates)
        return date_to_headline[closest]

    # ── PyTorch Dataset interface ─────────────────────────────────────────────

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
    """Custom collate to handle the list of sentiment headline strings."""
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
    fundamentals_path: str = "data/raw/AAPL_fundamentals.json",
    sentiment_path: str = "data/raw/AAPL_sentiment.csv",
    seq_len: int = 30,
    batch_size: int = 16,
    train_split: float = 0.8,
):
    """Returns (train_loader, val_loader) backed by real Phase 1+2+3 data."""
    dataset = RealFinancialDataset(
        csv_path=csv_path,
        fundamentals_path=fundamentals_path,
        sentiment_path=sentiment_path,
        seq_len=seq_len,
    )

    n = len(dataset)
    train_size = int(n * train_split)
    val_size   = n - train_size

    # Time-series split (no look-ahead bias)
    train_ds = torch.utils.data.Subset(dataset, range(0, train_size))
    val_ds   = torch.utils.data.Subset(dataset, range(train_size, n))

    # Calculate weights for training dataset to address class imbalance
    train_labels = [dataset.labels[i] for i in train_ds.indices]
    class_counts = np.bincount(train_labels, minlength=3)
    train_dataset = torch.utils.data.Subset(dataset, range(0, train_size))
    val_dataset   = torch.utils.data.Subset(dataset, range(train_size, n))

    # Create DataLoaders (Standard robust shuffle instead of WeightedSampler)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=real_collate_fn)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, drop_last=True, collate_fn=real_collate_fn)

    return train_loader, val_loader
