import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicAttentionFusion(nn.Module):
    def __init__(self, tcn_dim, sentiment_dim, fundamentals_dim, regime_dim=3, hidden_dim=64):
        """
        Dynamically fuses modalities using attention conditioned on the regime.
        """
        super(DynamicAttentionFusion, self).__init__()
        
        # Project all modalities to a common hidden dimension
        self.proj_tcn = nn.Linear(tcn_dim, hidden_dim)
        self.proj_sentiment = nn.Linear(sentiment_dim, hidden_dim)
        self.proj_fundamentals = nn.Linear(fundamentals_dim, hidden_dim)
        
        # Stability: LayerNorm ensures all modalities operate on the same scale
        self.ln_tcn = nn.LayerNorm(hidden_dim)
        self.ln_sent = nn.LayerNorm(hidden_dim)
        self.ln_fund = nn.LayerNorm(hidden_dim)
        
        self.hidden_dim = hidden_dim
        
        # Attention scoring layers conditioned on regime
        # To compute alpha_i = softmax(W_i * [h_i, h_regime])
        self.attn_tcn = nn.Linear(hidden_dim + regime_dim, 1)
        self.attn_sentiment = nn.Linear(hidden_dim + regime_dim, 1)
        self.attn_fundamentals = nn.Linear(hidden_dim + regime_dim, 1)

    def forward(self, tcn_embed, sentiment_embed, fundamentals_embed, regime_logits):
        """
        Args:
            tcn_embed: (batch_size, tcn_dim)
            sentiment_embed: (batch_size, sentiment_dim)
            fundamentals_embed: (batch_size, fundamentals_dim)
            regime_logits: (batch_size, regime_dim) - Raw outputs of the Regime Module
            
        Returns:
            fused_vector: (batch_size, hidden_dim)
            attention_weights: dict containing weights for interpretability
        """
        batch_size = tcn_embed.size(0)
        
        # 1. Project to common hidden space and apply stability norm
        h_tcn = self.ln_tcn(self.proj_tcn(tcn_embed)) # (B, H)
        h_sent = self.ln_sent(self.proj_sentiment(sentiment_embed)) # (B, H)
        h_fund = self.ln_fund(self.proj_fundamentals(fundamentals_embed)) # (B, H)
        
        # 2. Get Softmax probabilities of regime for conditioning
        # Using softmax to use probabilities instead of raw logits
        h_regime = F.softmax(regime_logits, dim=1) # (B, R)
        
        # 3. Compute attention scores
        # Concatenate modality embedding with regime embedding
        score_tcn = self.attn_tcn(torch.cat([h_tcn, h_regime], dim=1)) # (B, 1)
        score_sent = self.attn_sentiment(torch.cat([h_sent, h_regime], dim=1)) # (B, 1)
        score_fund = self.attn_fundamentals(torch.cat([h_fund, h_regime], dim=1)) # (B, 1)
        
        # Stack scores: (B, 3)
        scores = torch.cat([score_tcn, score_sent, score_fund], dim=1)
        
        # Softmax over modalities with Temperature Scaling (T=2.0)
        # Prevents the model from zeroing out classes in volatile TSLA data
        temperature = 2.0
        attn_weights = F.softmax(scores / temperature, dim=1) # (B, 3)
        
        # Extract individual weights: (B, 1)
        alpha_tcn = attn_weights[:, 0:1]
        alpha_sent = attn_weights[:, 1:2]
        alpha_fund = attn_weights[:, 2:3]
        
        # 4. Compute weighted sum
        fused_vector = (alpha_tcn * h_tcn) + (alpha_sent * h_sent) + (alpha_fund * h_fund) # (B, H)
        
        return fused_vector, {
            'tcn': alpha_tcn,
            'sentiment': alpha_sent,
            'fundamentals': alpha_fund
        }
