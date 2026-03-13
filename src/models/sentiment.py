import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class SentimentEncoder(nn.Module):
    def __init__(self, model_name="ProsusAI/finbert", freeze_bert=True):
        super(SentimentEncoder, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Freeze bert layers if configured to do so
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
                
    def forward(self, texts):
        # texts: a list of strings (e.g., news headlines)
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        # Move inputs to the same device as the model
        inputs = {k: v.to(self.bert.device) for k, v in inputs.items()}
        
        outputs = self.bert(**inputs)
        
        # We typically use the output of the [CLS] token for sentence-level tasks
        # which is the first token of the last hidden state
        cls_output = outputs.last_hidden_state[:, 0, :]
        return cls_output
