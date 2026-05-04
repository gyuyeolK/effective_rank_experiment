"""
Prepare FineWeb-Edu tokens for training.

Tokenizes a streaming subset of FineWeb-Edu with the GPT-2 tokenizer
and writes train.bin / val.bin in the same format as Karpathy's
nanoGPT (uint16 little-endian, no header).

Usage:
    python scripts/prepare_data.py \\
        --output-dir data/fineweb_edu \\
        --n-train-tokens 3_000_000_000 \\
        --n-val-tokens 10_000_000

Requires:
    pip install datasets tiktoken tqdm

For the (C) experiment we want around 2-3B training tokens for the
124M model. With block_size=1024, batch_size=8, grad_accum=4,
and 50k iters this consumes 50000 * 8 * 4 * 1024 = ~1.6B tokens, so
3B with some headroom is more than enough.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

DESCRIPTION = """\
Tokenize FineWeb-Edu (HuggingFaceFW/fineweb-edu) into uint16 token bins.
"""


def main():
    ap = argparse.ArgumentParser(description=DESCRIPTION)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--n-train-tokens', type=int, default=3_000_000_000)
    ap.add_argument('--n-val-tokens', type=int, default=10_000_000)
    ap.add_argument('--dataset', default='HuggingFaceFW/fineweb-edu',
                    help='HuggingFace dataset name')
    ap.add_argument('--config', default='sample-10BT',
                    help='HF dataset config (10B-token sample is plenty)')
    ap.add_argument('--num-proc', type=int, default=8)
    args = ap.parse_args()

    try:
        from datasets import load_dataset
        import tiktoken
        from tqdm import tqdm
    except ImportError as e:
        print(f'Missing dep: {e}\nInstall: pip install datasets tiktoken tqdm', file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    enc = tiktoken.get_encoding('gpt2')
    eot = enc.eot_token

    print(f'[INFO] Loading {args.dataset} ({args.config}) streaming...')
    ds = load_dataset(args.dataset, name=args.config, split='train', streaming=True)

    train_path = os.path.join(args.output_dir, 'train.bin')
    val_path = os.path.join(args.output_dir, 'val.bin')

    # We tokenize one document at a time, separating with EOT.
    # Skip the first N_VAL tokens for validation, then accumulate train.
    val_buf = []
    train_buf_size = 1024 * 1024 * 16  # write in 16MB chunks
    train_n_written = 0
    val_full = False

    train_f = open(train_path, 'wb')
    val_f = open(val_path, 'wb')
    val_n_written = 0

    chunk = []
    pbar = tqdm(total=args.n_train_tokens + args.n_val_tokens,
                desc='tokenizing', unit='tok')
    try:
        for example in ds:
            text = example.get('text', '')
            if not text:
                continue
            tokens = enc.encode_ordinary(text)
            tokens.append(eot)

            if not val_full:
                # Fill val first
                room = args.n_val_tokens - val_n_written
                take = min(room, len(tokens))
                np.array(tokens[:take], dtype=np.uint16).tofile(val_f)
                val_n_written += take
                pbar.update(take)
                tokens = tokens[take:]
                if val_n_written >= args.n_val_tokens:
                    val_full = True
                    val_f.close()

            if val_full and tokens:
                chunk.extend(tokens)
                if len(chunk) >= train_buf_size:
                    n_write = min(args.n_train_tokens - train_n_written, len(chunk))
                    np.array(chunk[:n_write], dtype=np.uint16).tofile(train_f)
                    train_n_written += n_write
                    pbar.update(n_write)
                    chunk = chunk[n_write:]
                    if train_n_written >= args.n_train_tokens:
                        break
        # Flush remainder
        if chunk and train_n_written < args.n_train_tokens:
            n_write = min(args.n_train_tokens - train_n_written, len(chunk))
            np.array(chunk[:n_write], dtype=np.uint16).tofile(train_f)
            train_n_written += n_write
            pbar.update(n_write)
    finally:
        pbar.close()
        train_f.close()
        if not val_f.closed:
            val_f.close()

    print(f'[INFO] train.bin: {train_n_written:,} tokens '
          f'({os.path.getsize(train_path) / 1e9:.2f} GB)')
    print(f'[INFO] val.bin:   {val_n_written:,} tokens '
          f'({os.path.getsize(val_path) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
