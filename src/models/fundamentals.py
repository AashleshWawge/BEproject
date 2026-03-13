import torch
import torch.nn as nn

class FundamentalsMLP(nn.Module):
    def __init__(self, num_numerical_features, categorical_embedding_dims, hidden_dim, output_dim, dropout=0.2):
        """
        Args:
            num_numerical_features: int, number of continuous features
            categorical_embedding_dims: list of tuples (num_categories, embedding_size)
            hidden_dim: int, size of hidden layers
            output_dim: int, final embedding dimensionality
        """
        super(FundamentalsMLP, self).__init__()
        
        # Categorical embeddings
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_categories, embed_size)
            for num_categories, embed_size in categorical_embedding_dims
        ])
        
        # Calculate total embedding size
        self.total_embed_dim = sum(e for _, e in categorical_embedding_dims)
        
        # Total input dimension for MLP
        self.input_dim = num_numerical_features + self.total_embed_dim
        
        # Multi-Layer Perceptron
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x_num, x_cat):
        """
        Args:
            x_num: Tensor of shape (batch_size, num_numerical_features)
            x_cat: Tensor of shape (batch_size, num_categorical_features), containing category indices
        """
        # Get embeddings for categorical features
        embeds = []
        for i, emp in enumerate(self.embeddings):
            # Pass i-th categorical feature column to its respective embedding layer
            embeds.append(emp(x_cat[:, i]))
            
        # Concatenate embeddings
        if len(embeds) > 0:
            x_cat_embed = torch.cat(embeds, dim=1)
            # Concatenate numerical and categorical features
            x = torch.cat([x_num, x_cat_embed], dim=1)
        else:
            x = x_num
            
        return self.mlp(x)
