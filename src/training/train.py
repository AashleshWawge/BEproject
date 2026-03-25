import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import torch.nn as nn
import torch.optim as optim
from src.models.hybrid_model import RegimeAwareHybridModel
# Phase 1: switched to real data loader
from src.data.real_data import get_real_dataloaders

def train_model(model, train_loader, val_loader, epochs=10, lr=1e-3, device='cuda' if torch.cuda.is_available() else 'cpu'):
    print(f"Training on {device} with learning rate {lr}...")
    model = model.to(device)

    # Class imbalance handling: Explicit inverse-frequency weights
    print("Calculating strict academic class weights to force all 3 predictions...")
    all_labels = []
    for batch in train_loader:
        all_labels.extend(batch['labels'].numpy())
    
    import numpy as np
    class_counts = np.bincount(all_labels)
    total_samples = sum(class_counts)
    
    # Calculate weights: total / count
    weights = [total_samples / c if c > 0 else 1.0 for c in class_counts]
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

    # Loss functions
    criterion_price  = nn.CrossEntropyLoss(weight=weights_tensor)   
    criterion_regime = nn.CrossEntropyLoss()                        

    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Weight for auxiliary regime loss
    lambda_regime = 0.5 
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct_preds = 0
        total_preds = 0
        
        for batch in train_loader:
            # Move to device
            price_seq = batch['price_seq'].to(device)
            sma_feat = batch['sma_feat'].to(device)
            fund_num = batch['fund_num'].to(device)
            fund_cat = batch['fund_cat'].to(device)
            labels = batch['labels'].to(device)
            regimes = batch['regimes'].to(device)
            sentiment_texts = batch['sentiment_texts'] 
            
            optimizer.zero_grad()
            
            # Forward pass
            price_logits, regime_logits, attn_weights = model(
                price_seq=price_seq,
                sma_feat=sma_feat,
                sentiment_texts=sentiment_texts,
                fund_num=fund_num,
                fund_cat=fund_cat
            )
            
            # Compute losses
            loss_price = criterion_price(price_logits, labels)
            loss_regime = criterion_regime(regime_logits, regimes)
            
            total_loss = loss_price + lambda_regime * loss_regime
            
            # Backward pass
            total_loss.backward()
            # Gradient clipping prevents exploding gradients (FinBERT can cause instability)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += total_loss.item()
            
            # Calculate accuracy
            _, preds = torch.max(price_logits, 1)
            correct_preds += torch.sum(preds == labels)
            total_preds += labels.size(0)
            
        train_acc = correct_preds.double() / total_preds
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                price_seq = batch['price_seq'].to(device)
                sma_feat = batch['sma_feat'].to(device)
                fund_num = batch['fund_num'].to(device)
                fund_cat = batch['fund_cat'].to(device)
                labels = batch['labels'].to(device)
                regimes = batch['regimes'].to(device)
                sentiment_texts = batch['sentiment_texts'] 
                
                price_logits, regime_logits, _ = model(
                    price_seq, sma_feat, sentiment_texts, fund_num, fund_cat
                )
                
                v_loss_price = criterion_price(price_logits, labels)
                v_loss_regime = criterion_regime(regime_logits, regimes)
                val_loss += (v_loss_price + lambda_regime * v_loss_regime).item()
                
                _, preds = torch.max(price_logits, 1)
                val_correct += torch.sum(preds == labels)
                val_total += labels.size(0)
                
        val_acc = val_correct.double() / val_total
        
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc:.4f}")
              
    return model

if __name__ == "__main__":

    # Instantiate Model
    print("Initializing Model...")
    # Phase 1: tcn_input_size=13 (OHLCV + SMA_50 + RSI_14 + MACD + Signal_Line + BB_upper + BB_lower + ATR + SPY_Return)
    # Phase 2: num_num_feats=5, cat_dims=[(12,4)] — 5 fundamentals, 1 sector (12 classes, embed=4)
    model = RegimeAwareHybridModel(
        tcn_input_size=13, tcn_channels=[16, 32, 64], tcn_output_size=64,
        num_num_feats=5, cat_dims=[(12, 4)],
        fund_hidden_dim=32, fund_output_dim=32,
        freeze_bert=True
    )

    # Get Data (Phase 1+2+3 — real price, fundamentals, and sentiment)
    print("Loading Real Data (AAPL Phase 1+2+3)...")
    train_loader, val_loader = get_real_dataloaders(
        csv_path='data/raw/AAPL_historical.csv',
        fundamentals_path='data/raw/AAPL_fundamentals.json',
        sentiment_path='data/raw/AAPL_sentiment.csv',
        seq_len=30,
        batch_size=8
    )
    
    # Train
    print("Starting Training Loop (30 epochs, strict explicit class weights)...")
    trained_model = train_model(model, train_loader, val_loader, epochs=30)
    
    print("Saving Model...")
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(trained_model.state_dict(), 'checkpoints/hybrid_model.pth')
    print("Done!")
