"""
Self-contained nanoGPT model.

Architecture matches Karpathy's nanoGPT and the GPT-2 124M baseline.
Default config:
    n_layer = 12
    n_head  = 12
    n_embd  = 768
    block_size = 1024
    vocab_size = 50304   # padded for efficiency
    dropout = 0.0

This file is deliberately small and dependency-free (only torch).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = False  # following nanoGPT, no biases in linears

    @classmethod
    def for_size(cls, name: str) -> 'GPTConfig':
        cfgs = {
            '64M': dict(n_layer=8, n_head=8, n_embd=512),
            '124M': dict(n_layer=12, n_head=12, n_embd=768),
            '350M': dict(n_layer=24, n_head=16, n_embd=1024),
            'tiny': dict(n_layer=2, n_head=4, n_embd=128, block_size=128, vocab_size=1024),
        }
        if name not in cfgs:
            raise ValueError(f'Unknown size {name}; choose from {list(cfgs)}')
        return cls(**cfgs[name])


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout_p = cfg.dropout

        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc   = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate='tanh')))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp  = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=nn.LayerNorm(cfg.n_embd, bias=cfg.bias),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # weight tying
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # Standard nanoGPT init for residual projections
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device, dtype=torch.long)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n


# --------------------- Layer-name pattern helpers ----------------------


def classify_layer(name: str) -> tuple[str, Optional[int]]:
    """
    Classify a parameter name into (matrix_kind, layer_idx).
    matrix_kind in {'wte', 'wpe', 'attn_qkv', 'attn_proj', 'mlp_fc',
                    'mlp_proj', 'ln', 'lm_head', 'other'}.
    layer_idx is set for transformer block params, None otherwise.
    """
    # transformer.h.<i>.attn.c_attn.weight, etc.
    if 'transformer.h.' in name:
        # extract block index
        try:
            after = name.split('transformer.h.')[1]
            idx = int(after.split('.')[0])
        except (IndexError, ValueError):
            idx = None
        if 'attn.c_attn.weight' in name:
            return 'attn_qkv', idx
        if 'attn.c_proj.weight' in name:
            return 'attn_proj', idx
        if 'mlp.c_fc.weight' in name:
            return 'mlp_fc', idx
        if 'mlp.c_proj.weight' in name:
            return 'mlp_proj', idx
        if 'ln_' in name:
            return 'ln', idx
    if name == 'transformer.wte.weight' or name == 'lm_head.weight':
        return 'wte', None
    if name == 'transformer.wpe.weight':
        return 'wpe', None
    if 'ln' in name:
        return 'ln', None
    return 'other', None


# --------------------- Smoke test --------------------------------------


if __name__ == '__main__':
    torch.manual_seed(0)
    for sz in ('tiny', '64M', '124M'):
        cfg = GPTConfig.for_size(sz)
        m = GPT(cfg)
        print(f'{sz}: n_params={m.num_params()/1e6:.1f}M, '
              f'n_layer={cfg.n_layer}, n_embd={cfg.n_embd}')
        # Show classification of all 2D params
        if sz == 'tiny':
            for name, p in m.named_parameters():
                if p.ndim == 2:
                    kind, idx = classify_layer(name)
                    print(f'  {name:60s} {str(tuple(p.shape)):>15s}  kind={kind} idx={idx}')

    # Forward pass smoke test
    cfg = GPTConfig.for_size('tiny')
    m = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = m(x, y)
    print(f'Forward: logits shape={tuple(logits.shape)}  loss={loss.item():.4f}')
