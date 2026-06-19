"""
Run this ONCE locally to regenerate notebooks/colab_test.ipynb with the
full Phase 1+2+3 data pipeline cells included.
Usage:  python generate_notebook.py
"""
import json, os

nb = {
  "nbformat": 4,
  "nbformat_minor": 4,
  "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.12", "extension": ".py",
                      "mimetype": "text/x-python", "codemirror_mode": {"name": "ipython", "version": 3},
                      "nbconvert_exporter": "python", "pygments_lexer": "ipython3",
                      "file_extension": ".py"}
  },
  "cells": [
    # ── Cell 0 – Title ─────────────────────────────────────────────────────
    {
      "cell_type": "markdown",
      "metadata": {"id": "intro"},
      "source": [
        "# Stock Market Prediction — Regime-Aware Hybrid Transformer\n",
        "\n",
        "**Full Phase 1 + 2 + 3 – Real Data Pipeline**\n",
        "- Phase 1: Real OHLCV + Technical Indicators (TCN input)\n",
        "- Phase 2: Company Fundamentals from yfinance (MLP input)\n",
        "- Phase 3: Date-Aligned Financial Headlines (FinBERT input)\n",
      ]
    },
    # ── Cell 1 – Install & Mount Drive ─────────────────────────────────────
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {"id": "setup"},
      "outputs": [],
      "source": [
        "# Install required packages\n",
        "!pip install -q torch transformers numpy pandas yfinance scikit-learn seaborn matplotlib\n",
        "\n",
        "import os, sys\n",
        "import torch\n",
        "from google.colab import drive\n",
        "\n",
        "# Mount Google Drive\n",
        "drive.mount('/content/drive')\n",
        "project_path = '/content/drive/MyDrive/BE project'\n",
        "sys.path.append(project_path)\n",
        "os.chdir(project_path)\n",
        "print(f'Working directory: {os.getcwd()}')\n",
        "print(f'GPU available: {torch.cuda.is_available()}')"
      ]
    },
    # ── Cell 2 – Download all real data ────────────────────────────────────
    {
      "cell_type": "markdown",
      "metadata": {"id": "data-dl"},
      "source": [
        "## Step 1 — Download Real Data (all 3 phases)\n",
        "This will create:\n",
        "- `data/raw/AAPL_historical.csv` — Phase 1: Price + Technical Indicators\n",
        "- `data/raw/AAPL_fundamentals.json` — Phase 2: Company Fundamentals\n",
        "- `data/raw/AAPL_sentiment.csv` — Phase 3: Date-Aligned Headlines"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {"id": "download-data"},
      "outputs": [],
      "source": [
        "!PYTHONPATH=. python src/data/download_real_data.py\n",
        "!PYTHONPATH=. python src/data/download_fundamentals.py\n",
        "!PYTHONPATH=. python src/data/download_sentiment.py"
      ]
    },
    # ── Cell 3 – Train ─────────────────────────────────────────────────────
    {
      "cell_type": "markdown",
      "metadata": {"id": "train-md"},
      "source": [
        "## Step 2 — Train the Full Hybrid Model on Real Data\n",
        "The model now trains on:\n",
        "- **926 real AAPL trading days** (30-day sliding windows)\n",
        "- **FinBERT** processing 48 real financial headlines aligned by date\n",
        "- **5 real fundamentals** (Market Cap, P/E x2, D/E, ROE) + sector embedding"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {"id": "train-model"},
      "outputs": [],
      "source": [
        "!PYTHONPATH=. python src/training/train.py"
      ]
    },
    # ── Cell 4 – Interpretability ───────────────────────────────────────────
    {
      "cell_type": "markdown",
      "metadata": {"id": "interp-md"},
      "source": [
        "## Step 3 — Interpretability: Dynamic Attention Weights\n",
        "Visualise how the model weights Price Trend vs Sentiment vs Fundamentals,\n",
        "conditioned on the detected market regime."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {"id": "viz-attention"},
      "outputs": [],
      "source": [
        "import sys, os\n",
        "sys.path.append('/content/drive/MyDrive/BE project')\n",
        "os.chdir('/content/drive/MyDrive/BE project')\n",
        "\n",
        "import torch\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "from src.models.hybrid_model import RegimeAwareHybridModel\n",
        "from src.data.real_data import get_real_dataloaders\n",
        "\n",
        "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n",
        "\n",
        "_, val_loader = get_real_dataloaders(\n",
        "    csv_path='data/raw/AAPL_historical.csv',\n",
        "    fundamentals_path='data/raw/AAPL_fundamentals_historical.csv',\n",
        "    sentiment_path='data/raw/AAPL_sentiment.csv',\n",
        "    seq_len=60, batch_size=5\n",
        ")\n",
        "batch = next(iter(val_loader))\n",
        "price_dim = batch['price_seq'].shape[-1]\n",
        "fund_dim = batch['fund_num'].shape[-1]\n",
        "\n",
        "# Must match the config in train.py\n",
        "model = RegimeAwareHybridModel(\n",
        "    tcn_input_size=price_dim, tcn_channels=[32, 64, 128], tcn_output_size=128,\n",
        "    num_num_feats=fund_dim, cat_dims=[(12, 4)],\n",
        "    fund_hidden_dim=64, fund_output_dim=64,\n",
        "    fusion_hidden_dim=128,\n",
        "    freeze_bert=True\n",
        ").to(device)\n",
        "\n",
        "ckpt = 'checkpoints/hybrid_model.pth'\n",
        "if os.path.exists(ckpt):\n",
        "    model.load_state_dict(torch.load(ckpt, map_location=device))\n",
        "    print('Loaded trained weights.')\n",
        "else:\n",
        "    print('No checkpoint found — using random weights.')\n",
        "\n",
        "model.eval()\n",
        "with torch.no_grad():\n",
        "    _, _, attn_weights = model(\n",
        "        batch['price_seq'].to(device),\n",
        "        batch['sma_feat'].to(device),\n",
        "        batch['sentiment_texts'],\n",
        "        batch['fund_num'].to(device),\n",
        "        batch['fund_cat'].to(device)\n",
        "    )\n",
        "\n",
        "weights_matrix = torch.cat([\n",
        "    attn_weights['tcn'],\n",
        "    attn_weights['sentiment'],\n",
        "    attn_weights['fundamentals']\n",
        "], dim=1).cpu().numpy()\n",
        "\n",
        "plt.figure(figsize=(9, 4))\n",
        "sns.heatmap(weights_matrix, annot=True, fmt='.3f', cmap='Blues',\n",
        "            xticklabels=['Price (TCN)', 'Sentiment (FinBERT)', 'Fundamentals (MLP)'])\n",
        "plt.title('Dynamic Attention Weights — Real AAPL Data')\n",
        "plt.ylabel('Batch Sample')\n",
        "plt.tight_layout()\n",
        "plt.show()"
      ]
    },
    # ── Cell 5 – Label Distribution ─────────────────────────────────────────
    {
      "cell_type": "markdown",
      "metadata": {"id": "stats-md"},
      "source": ["## Step 4 — Inspect Real Label Distribution"]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {"id": "label-dist"},
      "outputs": [],
      "source": [
        "import pandas as pd, numpy as np, matplotlib.pyplot as plt\n",
        "df = pd.read_csv('data/raw/AAPL_historical.csv', index_col=0, parse_dates=True)\n",
        "df.sort_index(inplace=True)\n",
        "df.dropna(inplace=True)\n",
        "close = df['Close'].values\n",
        "rets = np.diff(close) / close[:-1]\n",
        "labels = np.where(rets > 0.01, 'Up', np.where(rets < -0.01, 'Down', 'Neutral'))\n",
        "counts = pd.Series(labels).value_counts()\n",
        "counts.plot(kind='bar', color=['green','grey','red'], figsize=(6,4))\n",
        "plt.title('AAPL Next-Day Price Direction (2020–2024)')\n",
        "plt.ylabel('Count')\n",
        "plt.xticks(rotation=0)\n",
        "plt.tight_layout()\n",
        "plt.show()\n",
        "print(counts)"
      ]
    },
    # ── Cell 6 – Backtesting ───────────────────────────────────────────────
    {
      "cell_type": "markdown",
      "metadata": {"id": "backtest-md"},
      "source": [
        "## Step 5 — Backtesting (Out-of-Sample Evaluation)\n",
        "\n",
        "Run the model on **data it has never seen** (2023–2024).\n",
        "This proves whether the model generalizes beyond the training period.\n",
        "Outputs:\n",
        "- Classification report (Precision, Recall, F1 per class)\n",
        "- Confusion Matrix\n",
        "- Cumulative Returns vs. Buy-and-Hold"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {"id": "backtest-run"},
      "outputs": [],
      "source": [
        "!PYTHONPATH=. python src/training/backtest.py"
      ]
    },
    # ── Cell 7 – Export Model Checkpoints ────────────────────────────────────
    {
      "cell_type": "markdown",
      "metadata": {"id": "export-md"},
      "source": [
        "## Step 6 — Download Model Checkpoints\n",
        "\n",
        "Zip the trained model weights so you can download them to your local machine.\n",
        "Your Streamlit dashboard now performs LIVE PyTorch inference locally, so it only needs these weights!"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {"id": "export-run"},
      "outputs": [],
      "source": [
        "import shutil\n",
        "shutil.make_archive('checkpoints', 'zip', '.', 'checkpoints')\n",
        "print('\\n✅ Export complete! Downloading checkpoints.zip...')\n",
        "print('Extract its contents directly into C:\\\\\\\\BE project\\\\\\\\checkpoints\\\\\\\\ on your local machine.')\n",
        "\n",
        "from google.colab import files\n",
        "try:\n",
        "    files.download('checkpoints.zip')\n",
        "except:\n",
        "    print('Right click checkpoints.zip in the files pane to download manually.')"
      ]
    }
  ]
}

os.makedirs("notebooks", exist_ok=True)
out = "notebooks/colab_test.ipynb"
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print(f"Notebook written to {out}")