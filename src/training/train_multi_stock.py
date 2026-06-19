import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import joblib
from src.data.real_data import get_real_dataloaders
from src.models.hybrid_model import RegimeAwareHybridModel
from src.training.train import train_model, set_seed

def train_for_ticker(ticker):
    print(f"\n{'='*50}\nTRAINING MODEL FOR: {ticker}\n{'='*50}")
    
    # 1. Load data
    train_loader, val_loader = get_real_dataloaders(
        csv_path=f'data/raw/{ticker}_historical.csv',
        fundamentals_path=f'data/raw/{ticker}_fundamentals_historical.csv',
        sentiment_path=f'data/raw/{ticker}_sentiment.csv',
        seq_len=60,
        batch_size=32
    )

    # Access the dataset to get dimensions and scalers
    # Note: train_loader.dataset is a Subset, so we access .dataset
    full_dataset = train_loader.dataset.dataset
    price_dim = full_dataset.price_seqs.shape[-1]
    fund_dim  = full_dataset.fund_nums.shape[-1]

    # 2. Initialize Model
    model = RegimeAwareHybridModel(
        tcn_input_size=price_dim, tcn_channels=[32, 64, 128], tcn_output_size=128,
        num_num_feats=fund_dim, cat_dims=[(12, 4)],
        fund_hidden_dim=64, fund_output_dim=64,
        fusion_hidden_dim=128,
        freeze_bert=True
    )

    # 3. Train
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = train_model(model, train_loader, val_loader, epochs=30, device=device)

    # 4. SAVE MODEL & SCALERS (Crucial for Live Prediction)
    os.makedirs('checkpoints', exist_ok=True)
    
    # Save Model Weights
    model_path = f'checkpoints/{ticker}_model.pth'
    torch.save(model.state_dict(), model_path)
    
    # Save Scalers using joblib
    scaler_path = f'checkpoints/{ticker}_scalers.joblib'
    scalers = {
        'price_scaler': full_dataset.price_scaler,
        'fund_scaler': full_dataset.fund_scaler
    }
    joblib.dump(scalers, scaler_path)
    
    print(f"SUCCESS: Model saved to {model_path}")
    print(f"SUCCESS: Scalers saved to {scaler_path}")

if __name__ == "__main__":
    set_seed(42)
    tickers = ["AAPL", "MSFT", "TSLA", "NVDA", "AMZN"]
    
    for t in tickers:
        try:
            train_for_ticker(t)
        except Exception as e:
            print(f"Error training {t}: {e}")
