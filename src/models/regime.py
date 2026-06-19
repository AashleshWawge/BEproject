import torch
import torch.nn as nn
import torch.nn.functional as F

class RegimeDetectionModule(nn.Module):
    def __init__(self, tcn_output_dim, sma_dim=1, hidden_dim=32, num_regimes=3):
        """
        Classifies the market into regimes (e.g., Bull, Bear, Sideways)
        Args:
            tcn_output_dim: Dimension of features from the Temporal Learner
            sma_dim: Dimension of Moving Average engineered features (default 1 for 50-day SMA)
            hidden_dim: Hidden layer size
            num_regimes: Number of output classes (3 by default)
        """
        super(RegimeDetectionModule, self).__init__()
        
        self.input_dim = tcn_output_dim + sma_dim
        
        self.classifier = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), # Fix B7
            nn.ReLU(),
            nn.Dropout(0.2),            # Fix B7
            nn.Linear(hidden_dim, num_regimes)
        )
        
    def forward(self, tcn_features, sma_features):
        """
        Args:
            tcn_features: Tensor of shape (batch_size, tcn_output_dim)
            sma_features: Tensor of shape (batch_size, sma_dim)
        Returns:
            Logits for regime classification: (batch_size, num_regimes)
        """
        x = torch.cat([tcn_features, sma_features], dim=1)
        return self.classifier(x)
