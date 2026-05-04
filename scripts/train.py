"""
Train NanoGPT with rank profiling.

Usage:
    python scripts/train.py --config configs/124M_seed0.yaml

The script supports:
  - single GPU (default)
  - DDP via torchrun (set --ddp; pass --backend nccl)
  - bf16 / fp16 mixed precision
  - gradient accumulation
  - Muon (with optional Muon^2 second-moment) or AdamW

Outputs:
  <out_dir>/rank_log.jsonl     <- one record per (step, layer, matrix_type)
  <out_dir>/train_log.jsonl    <- one record per logging step (loss, etc.)
  <out_dir>/config_resolved.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Make package importable when running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rank_profiler.data import TokenDataset, synthetic_corpus
from rank_profiler.model import GPT, GPTConfig
from rank_profiler.muon import Muon
from rank_profiler.profiler import RankProfiler, log_schedule


# ----------------------------- Config -----------------------------------


@dataclass
class TrainConfig:
    # Run
    out_dir: str = 'runs/default'
    seed: int = 0
    eval_only: bool = False

    # Data
    train_bin: str = ''            # path to train.bin; empty -> synthetic
    val_bin: str = ''              # path to val.bin
    synth_tokens: int = 100_000    # only used if train_bin empty

    # Model
    model_size: str = '124M'       # 64M / 124M / 350M / tiny
    block_size: int = 1024
    vocab_size: int = 50304        # for openwebtext / fineweb
    dropout: float = 0.0

    # Optimization
    optimizer: str = 'muon'        # 'muon' | 'adamw'
    muon_squared: bool = False     # if optimizer=='muon': Muon^2 mode
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_beta2: float = 0.95
    weight_decay: float = 0.01
    adamw_lr: float = 6e-4
    adamw_betas: tuple = (0.9, 0.95)
    adamw_eps: float = 1e-8

    # Schedule
    max_iters: int = 50_000
    warmup_iters: int = 500
    lr_decay_iters: Optional[int] = None    # default: max_iters
    min_lr_factor: float = 0.1

    # Batching
    batch_size: int = 32           # micro-batch per device
    grad_accum: int = 1
    eval_iters: int = 100

    # Logging
    log_interval: int = 50
    eval_interval: int = 1000
    n_rank_logs: int = 30
    rank_log_min_step: int = 1

    # Hardware
    device: str = 'cuda'
    dtype: str = 'bfloat16'        # 'bfloat16' | 'float16' | 'float32'
    compile: bool = False          # torch.compile the model

    # DDP
    ddp: bool = False


def load_config(path: str, overrides: dict) -> TrainConfig:
    import yaml
    with open(path) as f:
        cfg_dict = yaml.safe_load(f) or {}
    cfg_dict.update({k: v for k, v in overrides.items() if v is not None})
    cfg = TrainConfig(**cfg_dict)
    return cfg


# ----------------------------- Schedules --------------------------------


def lr_at(it: int, cfg: TrainConfig, base_lr: float) -> float:
    decay = cfg.lr_decay_iters or cfg.max_iters
    if it < cfg.warmup_iters:
        return base_lr * (it + 1) / max(1, cfg.warmup_iters)
    if it >= decay:
        return base_lr * cfg.min_lr_factor
    p = (it - cfg.warmup_iters) / max(1, decay - cfg.warmup_iters)
    return base_lr * (cfg.min_lr_factor + (1 - cfg.min_lr_factor) * 0.5 * (1 + math.cos(math.pi * p)))


# ----------------------------- Train loop -------------------------------


def setup_ddp() -> tuple[bool, int, int, int]:
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        rank = int(os.environ['RANK'])
        world = int(os.environ['WORLD_SIZE'])
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(local_rank)
        return True, rank, world, local_rank
    return False, 0, 1, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out_dir', default=None)
    ap.add_argument('--seed', default=None, type=int)
    ap.add_argument('--max_iters', default=None, type=int)
    ap.add_argument('--device', default=None)
    ap.add_argument('--ddp', action='store_true', default=None)
    ap.add_argument('--compile', action='store_true', default=None)
    args = ap.parse_args()

    overrides = {k: v for k, v in vars(args).items() if k != 'config' and v is not None}
    cfg = load_config(args.config, overrides)

    is_ddp, rank, world, local_rank = (False, 0, 1, 0)
    if cfg.ddp:
        is_ddp, rank, world, local_rank = setup_ddp()
    is_main = (rank == 0)

    torch.manual_seed(cfg.seed + rank * 10000)
    np.random.seed(cfg.seed + rank * 10000)

    if is_main:
        os.makedirs(cfg.out_dir, exist_ok=True)
        # Save resolved config
        with open(os.path.join(cfg.out_dir, 'config_resolved.json'), 'w') as f:
            cfg_dict = asdict(cfg)
            cfg_dict['adamw_betas'] = list(cfg.adamw_betas)
            json.dump(cfg_dict, f, indent=2)

    device = cfg.device
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
        if is_main:
            print('[WARN] CUDA unavailable; falling back to CPU')

    # Data
    if cfg.train_bin:
        train_ds = TokenDataset(cfg.train_bin, cfg.block_size)
        val_ds = TokenDataset(cfg.val_bin, cfg.block_size) if cfg.val_bin else train_ds
    else:
        if is_main:
            print(f'[INFO] No train_bin provided; using {cfg.synth_tokens} synthetic tokens')
        toks = synthetic_corpus(cfg.vocab_size, cfg.synth_tokens, seed=cfg.seed)
        train_ds = TokenDataset(toks, cfg.block_size)
        val_ds = train_ds

    rng_train = np.random.default_rng(cfg.seed + rank * 10000 + 1)
    rng_val = np.random.default_rng(cfg.seed + rank * 10000 + 2)

    # Model
    gpt_cfg = GPTConfig.for_size(cfg.model_size)
    gpt_cfg.block_size = cfg.block_size
    gpt_cfg.vocab_size = cfg.vocab_size
    gpt_cfg.dropout = cfg.dropout
    model = GPT(gpt_cfg).to(device)
    if cfg.compile and device == 'cuda':
        model = torch.compile(model)
    if is_main:
        print(f'[INFO] Model: {cfg.model_size}, n_params={model.num_params() / 1e6:.1f}M')

    # Optimizer
    if cfg.optimizer == 'muon':
        optimizer = Muon(
            model.parameters(),
            lr=cfg.muon_lr,
            momentum=cfg.muon_momentum,
            weight_decay=cfg.weight_decay,
            ns_steps=cfg.muon_ns_steps,
            beta2=cfg.muon_beta2,
            muon_squared=cfg.muon_squared,
            adamw_lr=cfg.adamw_lr,
            adamw_betas=tuple(cfg.adamw_betas),
            adamw_eps=cfg.adamw_eps,
            adamw_weight_decay=cfg.weight_decay,
        )
    elif cfg.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.adamw_lr,
            betas=tuple(cfg.adamw_betas),
            eps=cfg.adamw_eps,
            weight_decay=cfg.weight_decay,
        )
    else:
        raise ValueError(f'Unknown optimizer: {cfg.optimizer}')

    # DDP wrap (after optimizer construction so optimizer sees the
    # underlying module parameters; standard nanoGPT pattern).
    if is_ddp:
        model = DDP(model, device_ids=[local_rank])

    # AMP context
    if cfg.dtype == 'bfloat16' and device == 'cuda':
        amp_dtype = torch.bfloat16
        amp_ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
        scaler = None  # no scaler for bf16
    elif cfg.dtype == 'float16' and device == 'cuda':
        amp_dtype = torch.float16
        amp_ctx = torch.amp.autocast(device_type='cuda', dtype=torch.float16)
        scaler = torch.amp.GradScaler('cuda')
    else:
        amp_dtype = torch.float32
        amp_ctx = nullcontext()
        scaler = None

    # Profiler (rank 0 only; other ranks see the same param buffers but
    # we want one log per machine, not per rank).
    profiler = None
    if is_main:
        sched = log_schedule(
            max_step=cfg.max_iters,
            n_log=cfg.n_rank_logs,
            min_step=cfg.rank_log_min_step,
        )
        rank_log_path = os.path.join(cfg.out_dir, 'rank_log.jsonl')
        # The profiler probes the unwrapped model
        underlying = model.module if is_ddp else model
        profiler = RankProfiler(
            model=underlying,
            optimizer=optimizer,
            steps_to_log=sched,
            output_path=rank_log_path,
            seed=cfg.seed,
            model_size=cfg.model_size,
        )
        print(f'[INFO] Rank profiler logging at steps: {sched[:5]}...{sched[-3:]} '
              f'(total {len(sched)})')

    train_log_path = os.path.join(cfg.out_dir, 'train_log.jsonl') if is_main else None

    @torch.no_grad()
    def evaluate(n_iters: int) -> float:
        model.eval()
        losses = []
        for _ in range(n_iters):
            x, y = val_ds.get_batch(cfg.batch_size, device, rng=rng_val)
            with amp_ctx:
                _, loss = model(x, y) if not is_ddp else model.module(x, y)
            losses.append(loss.item())
        model.train()
        return float(np.mean(losses))

    model.train()
    t0 = time.time()
    running_loss = 0.0
    running_n = 0

    for it in range(cfg.max_iters):
        # ----- LR scheduling -----
        muon_lr_now = lr_at(it, cfg, cfg.muon_lr)
        adamw_lr_now = lr_at(it, cfg, cfg.adamw_lr)
        for g in optimizer.param_groups:
            if 'adamw_lr' in g:        # Muon group (hybrid)
                g['lr'] = muon_lr_now
                g['adamw_lr'] = adamw_lr_now
            else:
                g['lr'] = adamw_lr_now

        # ----- Gradient accumulation -----
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for accum_idx in range(cfg.grad_accum):
            x, y = train_ds.get_batch(cfg.batch_size, device, rng=rng_train)
            if is_ddp:
                model.require_backward_grad_sync = (accum_idx == cfg.grad_accum - 1)
            with amp_ctx:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_loss += loss.item()

        # ----- Profile (after backward, before step) -----
        if profiler is not None:
            profiler.update_fallback_states()
            profiler.maybe_record(it + 1)

        # ----- Step -----
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        # ----- Logging -----
        running_loss += accum_loss
        running_n += 1
        if is_main and (it + 1) % cfg.log_interval == 0:
            avg = running_loss / running_n
            dt = time.time() - t0
            tok_per_s = (cfg.log_interval * cfg.batch_size * cfg.grad_accum
                         * cfg.block_size * world) / dt
            print(f'[step {it+1:6d}] loss={avg:.4f}  lr_muon={muon_lr_now:.4e}  '
                  f'lr_adamw={adamw_lr_now:.4e}  tok/s={tok_per_s:.0f}')
            with open(train_log_path, 'a') as f:
                f.write(json.dumps({
                    'step': it + 1, 'loss': avg, 'lr_muon': muon_lr_now,
                    'lr_adamw': adamw_lr_now, 'tok_per_s': tok_per_s,
                    'wall_time': time.time() - t0,
                }) + '\n')
            running_loss = 0.0
            running_n = 0
            t0 = time.time()

        if is_main and (it + 1) % cfg.eval_interval == 0:
            v = evaluate(cfg.eval_iters)
            print(f'[step {it+1:6d}] val_loss={v:.4f}')
            with open(train_log_path, 'a') as f:
                f.write(json.dumps({'step': it + 1, 'val_loss': v}) + '\n')

    if is_ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
