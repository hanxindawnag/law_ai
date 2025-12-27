from __future__ import annotations
import torch
import torch.nn as nn
from transformers import AutoModel

class MultiTaskLJP(nn.Module):
    def __init__(
        self,
        hf_model: str,
        n_charge: int,
        n_article: int,
        n_term: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(hf_model)
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)

        self.charge_head = nn.Linear(hidden, n_charge)                
        self.article_head = nn.Linear(hidden, n_article)              
        self.term_head = nn.Linear(hidden, n_term)                    

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                     
        cls = out.last_hidden_state[:, 0]
        h = self.drop(cls)
        return {
            "logits_charge": self.charge_head(h),
            "logits_article": self.article_head(h),
            "logits_term": self.term_head(h),
        }
