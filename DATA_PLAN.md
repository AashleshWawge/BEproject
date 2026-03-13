# Dataset Sources & Real Data Integration Plan

Currently, the project uses a `SyntheticFinancialDataset` that perfectly mimics the shape of the data needed by the architecture. This is designed to let you test the **code structure** immediately in Colab.

To transition to real data, we need scripts to pull data from public sources. Let's outline the plan.

## 1. Real Data Requirements
Based on the survey paper, we need:
*   **Price Data:** OHLCV (Open, High, Low, Close, Volume) data & Technical Indicators (SMA, RSI, MACD).
    *   *Source:* Yahoo Finance via `yfinance` library.
*   **Fundamental Data:** Market Cap, P/E Ratio, Revenue, Debt ratios.
    *   *Source:* Yahoo Finance via `yfinance` or Alpha Vantage (needs a free API key).
*   **Sentiment Data:** Financial News Headlines.
    *   *Source:* Kaggle (e.g., "Daily Financial News for 6000+ Stocks") or a news API.

## 2. Next Steps for Data Collection
I will write a Python script `src/data/download_real_data.py` that demonstrates how to fetch:
1.  Historical price data for a stock (e.g., Apple - `AAPL`) using `yfinance`.
2.  Calculate the 50-day Simple Moving Average (SMA) and other indicators.
3.  Fetch basic company fundamentals.

*Note: For sentiment, getting high-quality historical news data usually requires a Kaggle dataset download, as live APIs are restricted or paid.*

## 3. How to Run Right Now (with Synthetic Data)

You don't need real data to test the PyTorch models right now! You can run the whole pipeline in Google Colab to verify the Deep Learning architecture:

1.  **Zip the Project:** Zip the entire `BE project` folder on your computer.
2.  **Upload to Colab:** Open [Google Colab](https://colab.research.google.com/), and upload the zipped folder or drag the files securely into the Colab file explorer on the left.
3.  **Open the Notebook:** Open the `notebooks/colab_test.ipynb` file inside Colab.
4.  **Run Cells:** Run the cells from top to bottom.
    *   It will install necessary libraries (`torch`, `transformers`, etc.).
    *   It will run `src/training/train.py`, which generates the synthetic data, runs the TCN + FinBERT + MLP + Fusion layers, and trains the model for 2 epochs.
    *   It will display the Attention mechanism heatmap!