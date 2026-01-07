## transformer.py → how blocks are stacked into GPT

import torch
from torch import nn
from src.model.layers import TransformerBlock, LayerNorm

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.block_size = cfg["context_length"] 

        ## token embedding + Positional embedding
        self.token_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])

        # transformer blocks
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        #final layer norm
        self.norm_f = LayerNorm(cfg["emb_dim"])

        ## Language modeling head
        self.lm_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"],bias=False)

    def forward(self, idx):
        B, T = idx.shape
        assert T <= self.block_size

        ## Embedding
        tok_emb = self.token_emb(idx) # (B, T, C)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.pos_emb(pos) ## (T, C)
        
        x = tok_emb + pos_emb ## (B, T, C)

        ## Transformer blocks
        for block in self.blocks:
            x = block(x)

        ## Final normalization + head
        x = self.norm_f(x)
        logits = self.lm_head(x)

        return logits