import torch
import torch.nn as nn
from .tcn import PriceTCN
from .sentiment import SentimentEncoder
from .fundamentals import FundamentalsMLP
from .regime import RegimeDetectionModule
from .fusion import DynamicAttentionFusion

class RegimeAwareHybridModel(nn.Module):
    def __init__(self, 
                 # TCN Args
                 tcn_input_size, tcn_channels, tcn_output_size, tcn_kernel_size=2,
                 # Sentiment Args
                 freeze_bert=True, sentiment_output_size=768,
                 # Fundamentals Args
                 num_num_feats=10, cat_dims=[(5, 3), (10, 4)], fund_hidden_dim=32, fund_output_dim=32,
                 # Regime Args
                 sma_dim=1, num_regimes=3,
                 # Fusion & Output Args
                 fusion_hidden_dim=64, num_classes=3, dropout=0.2):
        super(RegimeAwareHybridModel, self).__init__()
        
        # 1. Encoders
        self.tcn = PriceTCN(input_size=tcn_input_size, num_channels=tcn_channels, 
                            output_size=tcn_output_size, kernel_size=tcn_kernel_size, dropout=dropout)
                            
        self.sentiment_encoder = SentimentEncoder(freeze_bert=freeze_bert)
        self.sentiment_bottleneck = nn.Sequential(
            nn.Linear(sentiment_output_size, 128), # Fix B6: Gradual bottleneck
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.fundamentals_encoder = FundamentalsMLP(num_numerical_features=num_num_feats,
                                                    categorical_embedding_dims=cat_dims,
                                                    hidden_dim=fund_hidden_dim,
                                                    output_dim=fund_output_dim,
                                                    dropout=dropout)
                                                    
        # 2. Regime Detection
        self.regime_module = RegimeDetectionModule(tcn_output_dim=tcn_output_size, 
                                                   sma_dim=sma_dim, 
                                                   num_regimes=num_regimes)
                                                   
        # 3. Dynamic Fusion
        self.fusion_layer = DynamicAttentionFusion(tcn_dim=tcn_output_size,
                                                   sentiment_dim=64, # Increased to match bottleneck
                                                   fundamentals_dim=fund_output_dim,
                                                   regime_dim=num_regimes,
                                                   hidden_dim=fusion_hidden_dim)
                                                   
        # 4. Classification Head
        self.classifier_hidden = nn.Sequential(
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.classifier_out = nn.Sequential(
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim // 2, num_classes)
        )
        
    def forward(self, price_seq, sma_feat, sentiment_texts, fund_num, fund_cat):
        """
        Args:
            price_seq: (batch_size, seq_len, num_price_features)
            sma_feat: (batch_size, sma_dim) - Engineering feature like 50-day SMA
            sentiment_texts: list of strings (len = batch_size)
            fund_num: (batch_size, num_numerical_features)
            fund_cat: (batch_size, num_categorical_features)
            
        Returns:
            price_logits: (batch_size, num_classes) - Main prediction: Up/Down/Neutral
            regime_logits: (batch_size, num_regimes) - Auxiliary output for regime
            attention_weights: dict of temporal, sentiment, fundamental weights
        """
        # Encode modalities
        tcn_embed = self.tcn(price_seq)
        sent_embed_raw = self.sentiment_encoder(sentiment_texts)
        sent_embed = self.sentiment_bottleneck(sent_embed_raw)
        fund_embed = self.fundamentals_encoder(fund_num, fund_cat)
        
        # Detect Regime
        regime_logits = self.regime_module(tcn_embed, sma_feat)
        
        # Fuse with attention
        fused_vector, attention_weights = self.fusion_layer(
            tcn_embed=tcn_embed,
            sentiment_embed=sent_embed,
            fundamentals_embed=fund_embed,
            regime_logits=regime_logits
        )
        
        # Final classification with residual connection
        fused_res = fused_vector + self.classifier_hidden(fused_vector)
        price_logits = self.classifier_out(fused_res)
        
        return price_logits, regime_logits, attention_weights
