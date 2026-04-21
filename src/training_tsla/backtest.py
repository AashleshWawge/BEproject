"""
Backtesting Script — evaluates the trained RegimeAwareHybridModel on held-out data.

Strategy:
  - TRAINING range  : 2020-01-01 → 2023-01-01 (3 years, in-sample)
  - BACKTEST range  : 2023-01-01 → 2024-01-01 (1 year, out-of-sample / never seen during training)

This mimics real-world deployment: you train on the past, then test on the future.

Run once on Colab:
    !PYTHONPATH=. python src/training/backtest.py
"""

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.hybrid_model_tsla import RegimeAwareHybridModel
from src.data_tsla.real_data import RealFinancialDataset, real_collate_fn
from torch.utils.data import DataLoader


# ── Config ────────────────────────────────────────────────────────────────────
DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'
CHECKPOINT_PATH = 'checkpoints/hybrid_model_tsla.pth'
LABEL_NAMES     = ['Down (0)', 'Neutral (1)', 'Up (2)']

# Train on 2020-2023, backtest on 2023-2024
TRAIN_END_DATE  = '2023-01-01'   # exclusive upper bound for training data


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model():
    """Load the trained model from checkpoint."""
    model = RegimeAwareHybridModel(
        tcn_input_size=13, tcn_channels=[16, 32, 64], tcn_output_size=64,
        num_num_feats=5, cat_dims=[(12, 4)],
        fund_hidden_dim=32, fund_output_dim=32,
        freeze_bert=False
    ).to(DEVICE)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"No checkpoint found at '{CHECKPOINT_PATH}'. "
            "Please run src/training/train.py first."
        )

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.eval()
    print(f"Loaded model weights from: {CHECKPOINT_PATH}")
    return model


def get_backtest_dataloader(
    csv_path='data/raw/TSLA_historical.csv',
    fundamentals_path='data/raw/TSLA_fundamentals.json',
    sentiment_path='data/raw/TSLA_sentiment.csv',
    seq_len=30,
    batch_size=16,
    train_end_date=TRAIN_END_DATE
):
    """
    Build a DataLoader using ONLY the out-of-sample (backtest) period.
    This is data the model has NEVER seen during training.
    """
    # Load full dataset
    full_dataset = RealFinancialDataset(
        csv_path=csv_path,
        fundamentals_path=fundamentals_path,
        sentiment_path=sentiment_path,
        seq_len=seq_len,
    )

    # Find the integer row index where the backtest period begins
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    # Keep dates as a column BEFORE resetting index
    df['date'] = pd.to_datetime(df.index, utc=True).tz_convert(None)  # parse + strip tz
    df.reset_index(drop=True, inplace=True)

    cutoff_mask = df['date'] >= pd.Timestamp(train_end_date)
    if not cutoff_mask.any():
        raise ValueError(f"train_end_date '{train_end_date}' is beyond the end of the CSV.")
    cutoff_idx = int(df.index[cutoff_mask].min())

    # Samples start at seq_len, so offset accordingly
    backtest_start = max(0, cutoff_idx - seq_len)
    backtest_indices = list(range(backtest_start, len(full_dataset)))

    print(f"Total dataset size:     {len(full_dataset)} samples")
    print(f"Backtest samples:       {len(backtest_indices)} (from row {backtest_start})")
    print(f"Backtest period starts: ~{train_end_date}")

    subset = torch.utils.data.Subset(full_dataset, backtest_indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, collate_fn=real_collate_fn)
    return loader


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(model, loader):
    """Run inference on all batches; return true labels and predicted labels."""
    all_preds  = []
    all_labels = []
    all_probs  = []

    first_batch_attn = None

    with torch.no_grad():
        for i, batch in enumerate(loader):
            price_seq       = batch['price_seq'].to(DEVICE)
            sma_feat        = batch['sma_feat'].to(DEVICE)
            fund_num        = batch['fund_num'].to(DEVICE)
            fund_cat        = batch['fund_cat'].to(DEVICE)
            labels          = batch['labels'].to(DEVICE)
            sentiment_texts = batch['sentiment_texts']

            price_logits, _, attn_weights = model(
                price_seq, sma_feat, sentiment_texts, fund_num, fund_cat
            )
            
            if i == 0:
                # Save just the first batch for visualization
                first_batch_attn = torch.cat([
                    attn_weights['tcn'],
                    attn_weights['sentiment'],
                    attn_weights['fundamentals']
                ], dim=1).cpu().numpy()

            probs = torch.softmax(price_logits, dim=1)
            _, preds = torch.max(price_logits, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs), first_batch_attn


def print_metrics(true_labels, pred_labels):
    """Print a full classification report."""
    acc = accuracy_score(true_labels, pred_labels)
    print(f"\n{'='*60}")
    print(f"  BACKTEST RESULTS  (out-of-sample, ~2023–2024)")
    print(f"{'='*60}")
    print(f"\n  Overall Accuracy : {acc*100:.2f}%")
    print(f"  Baseline (random): {100/3:.2f}%  (3-class random chance)")
    print(f"  Lift over random : {(acc - 1/3)*100:+.2f}pp\n")
    print(classification_report(true_labels, pred_labels, target_names=LABEL_NAMES))


def plot_confusion_matrix(true_labels, pred_labels):
    """Plot and save a confusion matrix heatmap."""
    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES
    )
    plt.title('Confusion Matrix — Backtest Period (~2023–2024)\nRow = Actual, Col = Predicted')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/confusion_matrix.png', dpi=150)
    plt.close()
    print("Confusion matrix saved to results/confusion_matrix.png")

def plot_attention_matrix(weights_matrix):
    """Plot and save the dynamic attention heatmap for the first batch."""
    if weights_matrix is None: return
    
    plt.figure(figsize=(9, 4))
    sns.heatmap(weights_matrix, annot=True, fmt='.3f', cmap='Blues',
                xticklabels=['Price (TCN)', 'Sentiment (FinBERT)', 'Fundamentals (MLP)'])
    plt.title('Dynamic Attention Weights — TSLA Out-of-Sample')
    plt.ylabel('Batch Sample')
    plt.tight_layout()
    plt.savefig('results/attention_matrix.png', dpi=150)
    plt.close()
    print("Attention matrix saved to results/attention_matrix.png")


def plot_cumulative_returns(true_labels, pred_labels,
                            csv_path='data/raw/TSLA_historical.csv',
                            seq_len=30, train_end_date=TRAIN_END_DATE):
    """
    Plot cumulative returns of a simple long/short strategy based on model predictions
    vs. a buy-and-hold TSLA baseline.

    Strategy:
        - If model predicts UP   → Long  (+1 × next-day return)
        - If model predicts DOWN → Short (-1 × next-day return)
        - If model predicts NEUTRAL → Flat (0)
    """
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    # Keep dates as a column BEFORE resetting index
    df['date'] = pd.to_datetime(df.index, utc=True).tz_convert(None)  # parse + strip tz
    df.reset_index(drop=True, inplace=True)

    cutoff_mask = df['date'] >= pd.Timestamp(train_end_date)
    cutoff_idx = int(df.index[cutoff_mask].min())
    backtest_start = max(0, cutoff_idx - seq_len)

    # Select returns for the backtest period
    # Returns align with predictions: return[i] = close[i+1] / close[i] - 1
    close = df['Close'].values
    all_returns = np.diff(close) / close[:-1]
    backtest_returns = all_returns[backtest_start: backtest_start + len(pred_labels)]

    # Strategy returns
    position = np.where(pred_labels == 2, 1,     # Long on Up
               np.where(pred_labels == 0, -1, 0)) # Short on Down, flat on Neutral
    strategy_returns = position * backtest_returns

    # Apply Stop-Loss
    # If the bot makes a bad trade (e.g. going short but the stock rockets up),
    # it gets stopped out at a maximum -2.0% loss for the day.
    strategy_returns = np.clip(strategy_returns, a_min=-0.02, a_max=None)

    # Cumulative returns
    cum_strategy = (1 + strategy_returns).cumprod()
    cum_bah      = (1 + backtest_returns).cumprod()    # Buy-and-hold baseline

    plt.figure(figsize=(11, 5))
    plt.plot(cum_bah,      label='Buy & Hold TSLA',     linewidth=2, color='steelblue')
    plt.plot(cum_strategy, label='Model Strategy',       linewidth=2, color='coral', linestyle='--')
    plt.axhline(1.0, color='grey', linestyle=':', linewidth=1)
    plt.title('Cumulative Returns — Model Strategy vs. Buy & Hold (Backtest ~2023–2024)')
    plt.xlabel('Trading Day')
    plt.ylabel('Portfolio Value (starting = 1.0)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('results/cumulative_returns.png', dpi=150)
    plt.show()
    print("Cumulative returns chart saved to results/cumulative_returns.png")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n=== Backtest: RegimeAwareHybridModel on TSLA (out-of-sample) ===\n")

    model  = load_model()
    loader = get_backtest_dataloader()

    print("\nRunning inference on backtest set...")
    true_labels, pred_labels, probs, first_batch_attn = evaluate(model, loader)

    print_metrics(true_labels, pred_labels)
    plot_attention_matrix(first_batch_attn)
    plot_confusion_matrix(true_labels, pred_labels)
    plot_cumulative_returns(true_labels, pred_labels)

    print("\nBacktest complete!")
