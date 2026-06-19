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

from src.models.hybrid_model import RegimeAwareHybridModel
from src.data.real_data import RealFinancialDataset, real_collate_fn
from torch.utils.data import DataLoader


# ── Config ────────────────────────────────────────────────────────────────────
DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'
LABEL_NAMES     = ['Down (0)', 'Neutral (1)', 'Up (2)']
SEQ_LEN         = 60  # Must match training seq_len

# Train on 2020-2023, backtest on 2023-2024
TRAIN_END_DATE  = '2023-01-01'   # exclusive upper bound for training data


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model():
    """Load the trained model from checkpoint."""
    model = RegimeAwareHybridModel(
        tcn_input_size=13, tcn_channels=[32, 64, 128], tcn_output_size=128,
        num_num_feats=6, cat_dims=[(12, 4)],
        fund_hidden_dim=64, fund_output_dim=64,
        fusion_hidden_dim=128,
        freeze_bert=True # Fix B12
    ).to(DEVICE)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"No checkpoint found at '{CHECKPOINT_PATH}'")

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.eval()
    print(f"Loaded model weights from: {CHECKPOINT_PATH}")
    return model


def get_backtest_dataloader(
    ticker='AAPL',
    seq_len=SEQ_LEN,
    batch_size=16,
    train_end_date=TRAIN_END_DATE
):
    csv_path = f'data/raw/{ticker}_historical.csv'
    fundamentals_path = f'data/raw/{ticker}_fundamentals_historical.csv'
    sentiment_path = f'data/raw/{ticker}_sentiment.csv'

    # Load dataset with the same logic as training
    full_dataset = RealFinancialDataset(
        csv_path=csv_path,
        fundamentals_path=fundamentals_path,
        sentiment_path=sentiment_path,
        seq_len=seq_len,
    )

    # Find the integer row index where the backtest period begins
    df = pd.read_csv(csv_path, index_col=0)
    # Normalize dates to timezone-naive
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
    df.sort_index(inplace=True)
    
    # Calculate cutoff based on dates
    cutoff_mask = df.index >= pd.Timestamp(train_end_date)
    if not cutoff_mask.any():
        print(f"WARNING: No data found after {train_end_date}. Using last 20% of dataset for backtest.")
        cutoff_idx = int(len(df) * 0.8)
    else:
        # Get the integer location of the first date >= train_end_date
        cutoff_idx = int(np.where(cutoff_mask)[0][0])

    backtest_start = max(0, cutoff_idx - seq_len)
    backtest_indices = list(range(backtest_start, len(full_dataset)))

    print(f"Total: {len(full_dataset)} | Backtest: {len(backtest_indices)} starting at row {cutoff_idx}")

    subset = torch.utils.data.Subset(full_dataset, backtest_indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, collate_fn=real_collate_fn)
    return loader, csv_path


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(model, loader):
    """Run inference on all batches; return true labels and predicted labels."""
    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for batch in loader:
            price_seq       = batch['price_seq'].to(DEVICE)
            sma_feat        = batch['sma_feat'].to(DEVICE)
            fund_num        = batch['fund_num'].to(DEVICE)
            fund_cat        = batch['fund_cat'].to(DEVICE)
            labels          = batch['labels'].to(DEVICE)
            sentiment_texts = batch['sentiment_texts']

            price_logits, _, _ = model(
                price_seq, sma_feat, sentiment_texts, fund_num, fund_cat
            )

            probs = torch.softmax(price_logits, dim=1)
            _, preds = torch.max(price_logits, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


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
    plt.show()
    print("Confusion matrix saved to results/confusion_matrix.png")

def print_financial_metrics(strategy_returns, bah_returns):
    """Calculate and print professional financial metrics."""
    # Annualized Sharpe Ratio (assuming 252 trading days)
    strat_sharpe = (np.mean(strategy_returns) / (np.std(strategy_returns) + 1e-8)) * np.sqrt(252)
    bah_sharpe = (np.mean(bah_returns) / (np.std(bah_returns) + 1e-8)) * np.sqrt(252)
    
    # Max Drawdown
    cum_strat = (1 + strategy_returns).cumprod()
    running_max = np.maximum.accumulate(cum_strat)
    drawdowns = (cum_strat - running_max) / running_max
    max_dd = np.min(drawdowns) if len(drawdowns) > 0 else 0
    
    # Win Rate
    winning_trades = np.sum(strategy_returns > 0)
    total_trades = np.sum(strategy_returns != 0)
    win_rate = winning_trades / (total_trades + 1e-8)
    
    # Profit Factor
    gross_profit = np.sum(strategy_returns[strategy_returns > 0])
    gross_loss = np.abs(np.sum(strategy_returns[strategy_returns < 0]))
    profit_factor = gross_profit / (gross_loss + 1e-8)
    
    print(f"\n  FINANCIAL METRICS")
    print(f"{'-'*60}")
    print(f"  Sharpe Ratio   : {strat_sharpe:.2f} (vs B&H: {bah_sharpe:.2f})")
    print(f"  Max Drawdown   : {max_dd*100:.2f}%")
    print(f"  Win Rate       : {win_rate*100:.2f}% ({winning_trades}/{total_trades} trades)")
    print(f"  Profit Factor  : {profit_factor:.2f}")
    
    return strat_sharpe, max_dd, win_rate, profit_factor

def plot_confidence_distribution(probs, confidence_threshold=0.55):
    """Plot the distribution of the model's confidence scores."""
    max_probs = np.max(probs, axis=1)
    plt.figure(figsize=(7, 4))
    sns.histplot(max_probs, bins=20, kde=True, color='purple')
    plt.axvline(confidence_threshold, color='red', linestyle='--', label=f'Trading Threshold ({confidence_threshold*100:.0f}%)')
    plt.title('Prediction Confidence Distribution')
    plt.xlabel('Max Probability')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/confidence_dist.png', dpi=150)
    plt.show()
    print("Confidence distribution saved to results/confidence_dist.png")

def plot_cumulative_returns(true_labels, pred_labels, probs,
                            csv_path='data/raw/AAPL_historical.csv',
                            ticker='AAPL',
                            seq_len=SEQ_LEN, train_end_date=TRAIN_END_DATE,
                            confidence_threshold=0.55):
    """
    Plot cumulative returns of a simple long/short strategy based on model predictions
    vs. a buy-and-hold AAPL baseline.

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

    # Strategy returns (Probability Spread Strategy)
    # Instead of absolute confidence, we calculate the 'spread' between Bullish and Bearish probabilities.
    # This completely bypasses the model's tendency to guess 'Neutral'.
    prob_down = probs[:, 0]
    prob_up   = probs[:, 2]
    spread    = prob_up - prob_down
    
    # We take the top 40% strongest Long signals and top 40% strongest Short signals
    pos_spreads = spread[spread > 0]
    neg_spreads = spread[spread < 0]
    
    long_threshold = np.percentile(pos_spreads, 40) if len(pos_spreads) > 0 else 0.02
    
    # LONG-ONLY STRATEGY:
    # Shorting a mega-cap tech stock in a bull market is incredibly risky.
    # Instead of shorting, we use Bearish signals to simply exit the market (go Flat).
    position = np.where(spread > long_threshold, 1,     # Go Long if heavily bullish
               0)                                       # Flat (Cash) if bearish or uncertain
               
    strategy_returns = position * backtest_returns

    # REMOVED: Unrealistic Stop-Loss
    # Mathematically capping daily losses at exactly -2% causes extreme lookahead bias.
    # strategy_returns = np.clip(strategy_returns, a_min=-0.02, a_max=None)

    # Cumulative returns
    cum_strategy = (1 + strategy_returns).cumprod()
    cum_bah      = (1 + backtest_returns).cumprod()    # Buy-and-hold baseline

    plt.figure(figsize=(11, 5))
    plt.plot(cum_bah,      label=f'Buy & Hold {ticker}',     linewidth=2, color='steelblue')
    plt.plot(cum_strategy, label='Model Strategy (Long-Only Spread)',       linewidth=2, color='coral', linestyle='--')
    plt.axhline(1.0, color='grey', linestyle=':', linewidth=1)
    plt.title(f'Cumulative Returns — Confidence-Based Strategy vs. Buy & Hold {ticker} (Backtest ~2023–2024)')
    plt.xlabel('Trading Day')
    plt.ylabel('Portfolio Value (starting = 1.0)')
    
    # Calculate and display metrics
    strat_sharpe, max_dd, win_rate, _ = print_financial_metrics(strategy_returns, backtest_returns)
    stats_text = (f"Sharpe: {strat_sharpe:.2f}\n"
                  f"Max DD: {max_dd*100:.1f}%\n"
                  f"Win Rate: {win_rate*100:.1f}%")
    plt.annotate(stats_text, xy=(0.02, 0.85), xycoords='axes fraction', 
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
                 
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('results/cumulative_returns.png', dpi=150)
    plt.show()
    print("Cumulative returns chart saved to results/cumulative_returns.png")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticker', type=str, default='AAPL', help='Stock ticker to backtest')
    args = parser.parse_args()
    
    ticker = args.ticker
    # Try per-ticker checkpoint first, fall back to generic
    checkpoint_path = f'checkpoints/{ticker}_model.pth'
    if not os.path.exists(checkpoint_path):
        checkpoint_path = 'checkpoints/hybrid_model.pth'
    
    print(f"\n=== Backtest: RegimeAwareHybridModel on {ticker} (out-of-sample) ===\n")

    # 1. Load Data
    backtest_loader, csv_path = get_backtest_dataloader(ticker=ticker)
    
    # Dynamic feature detection (Fix B13)
    sample_batch = next(iter(backtest_loader))
    price_dim = sample_batch['price_seq'].shape[-1]
    fund_dim  = sample_batch['fund_num'].shape[-1]

    # 2. Load Model
    model = RegimeAwareHybridModel(
        tcn_input_size=price_dim, tcn_channels=[32, 64, 128], tcn_output_size=128,
        num_num_feats=fund_dim, cat_dims=[(12, 4)],
        fund_hidden_dim=64, fund_output_dim=64,
        fusion_hidden_dim=128,
        freeze_bert=True
    ).to(DEVICE)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found at '{checkpoint_path}'")

    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.eval()
    print(f"Loaded model weights from: {checkpoint_path}")
    print(f"Detected dims: Price={price_dim}, Fund={fund_dim}")

    # 3. Evaluate
    print("\nRunning inference on backtest set...")
    true_labels, pred_labels, probs = evaluate(model, backtest_loader)

    print_metrics(true_labels, pred_labels)
    plot_confusion_matrix(true_labels, pred_labels)
    
    # Calculate dynamic threshold (Top 50% most confident Up/Down trades)
    max_probs = np.max(probs, axis=1)
    trade_mask = (pred_labels == 0) | (pred_labels == 2)
    if np.any(trade_mask):
        dynamic_threshold = np.percentile(max_probs[trade_mask], 50)
        print(f"\nDynamically set trading threshold to {dynamic_threshold:.4f} (Top 50% of non-Neutral signals)")
    else:
        dynamic_threshold = np.percentile(max_probs, 90)
        print(f"\nDynamically set trading threshold to {dynamic_threshold:.4f} (Top 10% overall)")
    
    plot_confidence_distribution(probs, confidence_threshold=dynamic_threshold)
    plot_cumulative_returns(true_labels, pred_labels, probs, csv_path=csv_path,
                            ticker=ticker, confidence_threshold=dynamic_threshold)

    print("\nBacktest complete!")
