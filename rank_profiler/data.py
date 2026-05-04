"""
Minimal data loader for NanoGPT pretraining.

We expect either:
  - A binary file of np.uint16 tokens (matching nanoGPT's data prep).
    See https://github.com/karpathy/nanoGPT for prepare scripts.
  - A torch tensor of token ids (for tiny tests).

This module deliberately does *not* tokenize. Run nanoGPT's
data/openwebtext/prepare.py or data/fineweb/prepare.py to produce
train.bin / val.bin first. Or use the synthetic generator below for
sanity testing.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch


class TokenDataset:
    """Wraps a token stream (numpy memmap or torch tensor)."""

    def __init__(self, source, block_size: int):
        self.block_size = block_size
        if isinstance(source, str):
            assert os.path.exists(source), f'No such file: {source}'
            # nanoGPT default: uint16 little-endian
            self.data = np.memmap(source, dtype=np.uint16, mode='r')
        elif isinstance(source, torch.Tensor):
            self.data = source.cpu().numpy().astype(np.uint16)
        elif isinstance(source, np.ndarray):
            self.data = source.astype(np.uint16)
        else:
            raise TypeError(f'Unsupported source type {type(source)}')

    def __len__(self) -> int:
        return max(0, len(self.data) - self.block_size - 1)

    def get_batch(self, batch_size: int, device: str = 'cpu',
                  rng: Optional[np.random.Generator] = None) -> tuple[torch.Tensor, torch.Tensor]:
        if rng is None:
            rng = np.random.default_rng()
        ix = rng.integers(0, len(self), size=batch_size)
        x = np.stack([self.data[i:i + self.block_size].astype(np.int64) for i in ix])
        y = np.stack([self.data[i + 1:i + 1 + self.block_size].astype(np.int64) for i in ix])
        x = torch.from_numpy(x)
        y = torch.from_numpy(y)
        if device != 'cpu':
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        return x, y


def synthetic_corpus(vocab_size: int, n_tokens: int, seed: int = 0) -> np.ndarray:
    """
    Synthesize a token stream with simple bigram structure so that
    a model has *something* to learn. Use only for sanity-test runs;
    real measurements need a real corpus.
    """
    rng = np.random.default_rng(seed)
    # Two-state Markov chain over disjoint vocab halves for a tiny signal.
    half = vocab_size // 2
    state = 0
    tokens = np.empty(n_tokens, dtype=np.uint16)
    for i in range(n_tokens):
        if state == 0:
            t = int(rng.integers(0, half))
            if rng.random() < 0.1:
                state = 1
        else:
            t = int(rng.integers(half, vocab_size))
            if rng.random() < 0.1:
                state = 0
        tokens[i] = t
    return tokens


if __name__ == '__main__':
    toks = synthetic_corpus(vocab_size=1024, n_tokens=20_000, seed=0)
    ds = TokenDataset(toks, block_size=128)
    print(f'Dataset size: {len(ds)} starts')
    x, y = ds.get_batch(batch_size=4, device='cpu')
    print(f'Batch shapes: x={tuple(x.shape)} y={tuple(y.shape)}')
    print(f'x[0,:10] = {x[0,:10].tolist()}')
