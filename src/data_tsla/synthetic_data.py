import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SyntheticFinancialDataset(Dataset):
    """
    Generates synthetic data matching the expected inputs for the RegimeAwareHybridModel.
    Useful for testing the architecture graph and ensuring shapes match.
    """
    def __init__(self, num_samples=100, seq_len=30, num_price_feats=5, 
                 sma_dim=1, num_num_feats=10, num_cat_feats=2, cat_sizes=[5, 10]):
        self.num_samples = num_samples
        
        # Temporal Price Data (e.g. OHLCV)
        self.price_seq = torch.randn(num_samples, seq_len, num_price_feats)
        
        # Engineered Feature (e.g. 50-day SMA Momentum)
        self.sma_feat = torch.randn(num_samples, sma_dim)
        
        # Sentiment Texts (Mock headlines)
        self.sentiment_texts = [f"This is a mocked financial headline for sample {i} indicating mixed market signals." for i in range(num_samples)]
        
        # Fundamentals
        self.fund_num = torch.randn(num_samples, num_num_feats)
        
        # Categorical fundamentals (e.g. Sector ID, Market Cap Bin)
        self.fund_cat = torch.zeros(num_samples, num_cat_feats, dtype=torch.long)
        for i, size in enumerate(cat_sizes):
            self.fund_cat[:, i] = torch.randint(0, size, (num_samples,))
            
        # Target Labels
        # 3 classes: Down (0), Neutral (1), Up (2)
        self.labels = torch.randint(0, 3, (num_samples,))
        
        # True Regimes (for auxiliary loss, 0: Bear, 1: Sideways, 2: Bull)
        self.regimes = torch.randint(0, 3, (num_samples,))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return {
            'price_seq': self.price_seq[idx],
            'sma_feat': self.sma_feat[idx],
            'sentiment_text': self.sentiment_texts[idx],
            'fund_num': self.fund_num[idx],
            'fund_cat': self.fund_cat[idx],
            'label': self.labels[idx],
            'regime': self.regimes[idx]
        }

def custom_collate_fn(batch):
    """
    Need a custom collate function because sentiment_texts are strings.
    """
    price_seq = torch.stack([item['price_seq'] for item in batch])
    sma_feat = torch.stack([item['sma_feat'] for item in batch])
    fund_num = torch.stack([item['fund_num'] for item in batch])
    fund_cat = torch.stack([item['fund_cat'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    regimes = torch.stack([item['regime'] for item in batch])
    
    sentiment_texts = [item['sentiment_text'] for item in batch]
    
    return {
        'price_seq': price_seq,
        'sma_feat': sma_feat,
        'sentiment_texts': sentiment_texts,
        'fund_num': fund_num,
        'fund_cat': fund_cat,
        'labels': labels,
        'regimes': regimes
    }

def get_dataloaders(batch_size=16):
    train_dataset = SyntheticFinancialDataset(num_samples=200)
    val_dataset = SyntheticFinancialDataset(num_samples=50)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)
    
    return train_loader, val_loader
