import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from src.models.hybrid_model import RegimeAwareHybridModel
# Phase 1: switched to real data loader
from src.data.real_data import get_real_dataloaders
import math
import random

def set_seed(seed=42):
    """Ensure reproducible training runs so accuracy doesn't wildly fluctuate."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, label_smoothing=0.1):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing, reduction='none')

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

def train_model(model, train_loader, val_loader, epochs=10, lr=1e-3, device='cuda' if torch.cuda.is_available() else 'cpu'):
    print(f"Training on {device} with learning rate {lr}...")
    model = model.to(device)

    all_labels = []
    for batch in train_loader:
        all_labels.extend(batch['labels'].numpy())
    
    import numpy as np
    class_counts = np.bincount(all_labels)
    total_samples = sum(class_counts)
    # Compute base weights from inverse frequency
    base_weights = total_samples / (len(class_counts) * class_counts + 1e-5)
    # Manually boost Up/Down to discourage Neutral collapse
    # Even with balanced data, we want the model to be penalised MORE for missing Up/Down
    base_weights[0] *= 1.5  # Down
    base_weights[1] *= 0.7  # Neutral (reduce its importance)
    base_weights[2] *= 1.5  # Up
    class_weights_tensor = torch.tensor(base_weights, dtype=torch.float32).to(device)

    # Use Focal Loss WITHOUT label smoothing (smoothing causes Neutral collapse)
    criterion_price  = FocalLoss(weight=class_weights_tensor, gamma=2.0, label_smoothing=0.0)   
    criterion_regime = nn.CrossEntropyLoss(label_smoothing=0.0)

    # Switch to AdamW with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Cosine Annealing with Warmup
    warmup_epochs = 3
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
        
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    lambda_regime = 0.1  # Reduced from 0.5 — regime was dominating price prediction
    best_val_loss = float('inf')
    patience = 10 # Increased patience
    counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct_preds = 0
        total_preds = 0
        
        for batch in train_loader:
            price_seq = batch['price_seq'].to(device)
            sma_feat = batch['sma_feat'].to(device)
            fund_num = batch['fund_num'].to(device)
            fund_cat = batch['fund_cat'].to(device)
            labels = batch['labels'].to(device)
            regimes = batch['regimes'].to(device)
            sentiment_texts = batch['sentiment_texts'] 
            
            optimizer.zero_grad()
            price_logits, regime_logits, _ = model(price_seq, sma_feat, sentiment_texts, fund_num, fund_cat)
            
            loss_price = criterion_price(price_logits, labels)
            loss_regime = criterion_regime(regime_logits, regimes)
            total_loss = loss_price + lambda_regime * loss_regime
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += total_loss.item()
            
            _, preds = torch.max(price_logits, 1)
            correct_preds += torch.sum(preds == labels)
            total_preds += labels.size(0)
            
        train_acc = correct_preds.double() / total_preds
        scheduler.step() # Step LR scheduler (Fix B4)
        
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
                
                price_logits, regime_logits, _ = model(price_seq, sma_feat, sentiment_texts, fund_num, fund_cat)
                
                v_loss_price = criterion_price(price_logits, labels)
                v_loss_regime = criterion_regime(regime_logits, regimes)
                val_loss += (v_loss_price + lambda_regime * v_loss_regime).item()
                
                _, preds = torch.max(price_logits, 1)
                val_correct += torch.sum(preds == labels)
                val_total += labels.size(0)
                
        val_acc = val_correct.double() / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}/{epochs} | LR: {scheduler.get_last_lr()[0]:.6f} | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")

        # Fix B9: Early Stopping & Best Model Saving
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs('checkpoints', exist_ok=True)
            torch.save(model.state_dict(), 'checkpoints/hybrid_model.pth')
            print(f"  --> Best model saved with val_loss: {best_val_loss:.4f}")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break
              
    return model

if __name__ == "__main__":
    set_seed(42) # Lock in the random seed for stable, reproducible accuracy
    print("Loading Real Data (Phase 1+2+3)...")
    train_loader, val_loader = get_real_dataloaders(
        csv_path='data/raw/AAPL_historical.csv',
        fundamentals_path='data/raw/AAPL_fundamentals_historical.csv',
        sentiment_path='data/raw/AAPL_sentiment.csv',
        seq_len=60,
        batch_size=32 # Increased batch size
    )

    # Dynamic feature detection (Fix B13)
    sample_batch = next(iter(train_loader))
    price_dim = sample_batch['price_seq'].shape[-1]
    fund_dim  = sample_batch['fund_num'].shape[-1]
    
    print(f"Initializing Model with detected dimensions: Price={price_dim}, Fundamentals={fund_dim}")
    model = RegimeAwareHybridModel(
        tcn_input_size=price_dim, tcn_channels=[32, 64, 128], tcn_output_size=128,
        num_num_feats=fund_dim, cat_dims=[(12, 4)],
        fund_hidden_dim=64, fund_output_dim=64,
        fusion_hidden_dim=128,
        freeze_bert=True
    )
    
    print("Starting Training Loop (50 epochs, Warmup Scheduler, Early Stopping)...")
    train_model(model, train_loader, val_loader, epochs=50)
    print("Training finished!")

