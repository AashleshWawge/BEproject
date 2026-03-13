# BE Project

This repository contains the codebase for the BE Project. The project involves gathering real-world financial data, calculating fundamentals and sentiment, and running a regime-aware hybrid model for financial predictions using PyTorch.

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/AashleshWawge/BEproject.git
cd BEproject
```

### 2. Set Up a Virtual Environment (Recommended)
It is highly recommended to use a virtual environment to manage dependencies.

**On Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Required Dependencies
Once the virtual environment is activated, install all necessary packages using `pip`:
```bash
pip install -r requirements.txt
```

### 4. Download / Prepare Data
Before training the model, you need to collect the financial data. Run the following scripts in order:
```bash
python src/data/download_real_data.py
python src/data/download_fundamentals.py
python src/data/download_sentiment.py
```

### 5. Train and Backtest the Model
You can now proceed to train the model and run backtests:
```bash
# Train the model
python src/training/train.py

# Run backtesting using the trained model
python src/training/backtest.py
```
