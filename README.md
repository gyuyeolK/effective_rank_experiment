# Effective Rank Measurement on NanoGPT

This package implements the **(C) reality check** step of the
EF21-Muon²-Dion paper plan: measuring the effective rank of NanoGPT's
optimizer-state matrices to determine whether the mixed leverage-aware
selector lemma is applicable to LLM training.

## What this package measures

For every 2D parameter in NanoGPT-124M, at logarithmically-spaced
training steps, we record:

- **Three matrix types**:
  - `G_t` — raw stochastic gradient
  - `M_t` — Muon momentum (no preconditioning)
  - `S̃_t` — Muon² preconditioned momentum, the matrix that enters
    the selector + Newton–Schulz pipeline
- **Three effective-rank notions**:
  - `stable_rank` = ‖M‖_F² / ‖M‖_op² (the canonical RNLA effective rank)
  - `eff_rank_topk` = exp(H(p)), p_i = σ_i² / Σσ_j², from top-K SVD
  - `eps_rank` = |{i : σ_i ≥ ε σ_1}| at ε ∈ {0.01, 0.1}
- **Top-K=100 singular values** for each matrix (post-hoc analysis)

## Repository layout

```
effective_rank_experiment/
├── rank_profiler/            # core library (importable)
│   ├── profiler.py           # RankProfiler + randomized SVD
│   ├── muon.py               # minimal Muon / Muon² implementation
│   ├── model.py              # NanoGPT model definition
│   └── data.py               # token data loader + synthetic fallback
├── scripts/                  # entry points
│   ├── train.py              # main training + profiling loop
│   ├── analyze.py            # produces Plots C1, C3, C4, C5 (and C2 if multi-size)
│   ├── compare_precond.py    # Muon vs Muon² side-by-side
│   ├── prepare_data.py       # tokenizes FineWeb-Edu to .bin
│   └── launch_all.sh         # multi-seed launcher
├── configs/                  # YAML experiment configs
│   ├── tiny_smoke.yaml
│   ├── 124M_muon2_seed{0,1,2}.yaml
│   └── 124M_muon_seed0.yaml
└── plots/                    # output plots land here
```

## Quick start (sanity check, 1 minute, CPU)

```bash
pip install torch numpy matplotlib pyyaml
python scripts/train.py --config configs/tiny_smoke.yaml
python scripts/analyze.py --run-dir runs/tiny_smoke --out-dir plots/tiny_smoke
ls plots/tiny_smoke/
```

You should see five PNGs (C1 plus C3–C5 plus C2-stub) in
`plots/tiny_smoke/`. If everything works, move on to the real run.

## Full (C) measurement run

### 1. Prepare data

```bash
pip install datasets tiktoken tqdm
python scripts/prepare_data.py \
    --output-dir data/fineweb_edu \
    --n-train-tokens 3_000_000_000 \
    --n-val-tokens 10_000_000
```

This takes ~1–2 hours on a fast CPU and produces ~6 GB of token bins.
You can also point `train_bin` / `val_bin` in the configs at any
existing nanoGPT-format `.bin` files (e.g., openwebtext).

### 2. Train all four runs

For three Muon² seeds + one vanilla Muon ablation:

```bash
# single A100/H100 80GB (sequential, ~48h total)
bash scripts/launch_all.sh

# 4xA100 DDP (sequential, ~14h total)
GPUS=4 bash scripts/launch_all.sh

# only one task at a time
bash scripts/launch_all.sh seed0
```

Each run produces:
- `runs/<name>/rank_log.jsonl` — the measurement data
- `runs/<name>/train_log.jsonl` — loss + throughput
- `runs/<name>/config_resolved.json` — the exact config used

### 3. Generate Plots C1–C5

```bash
# Pool seeds 0,1,2 (same model size) for C1, C3, C4, C5
python scripts/analyze.py \
    --run-dir runs/124M_muon2_seed0 runs/124M_muon2_seed1 runs/124M_muon2_seed2 \
    --out-dir plots/124M_muon2

# For Plot C2 across model sizes, add --extra-run-dir flags pointing to
# additional model-size run dirs (run separately):
python scripts/analyze.py \
    --run-dir runs/124M_muon2_seed0 runs/124M_muon2_seed1 runs/124M_muon2_seed2 \
    --extra-run-dir runs/64M_muon2_seed0 runs/350M_muon2_seed0 \
    --out-dir plots/124M_muon2

# Muon vs Muon² spectrum comparison (the ablation plot)
python scripts/compare_precond.py \
    --muon2-runs runs/124M_muon2_seed0 runs/124M_muon2_seed1 runs/124M_muon2_seed2 \
    --muon-runs  runs/124M_muon_seed0 \
    --out-dir plots/124M_compare
```

## Decision criteria for the lemma's applicability

The whole point of this experiment is to determine which **scenario**
we are in. Read off Plot C1 + C2 + C5:

| Scenario | Observation | Lemma form | Paper proceeds as |
|---|---|---|---|
| A | r_stable = O(√m) or smaller | clean | best case, drop scenarios |
| B | r_stable = O(m^c), c ∈ (0.5, 1) | mild log loss | main result with α threshold |
| C | r_stable = Θ(m) | needs ε-rank reformulation | rewrite Section 4.2 around top-spectral-mass capture |
| D | strong time variation | time-dependent r(t) | lemma valid only mid/late training |
| E | layer-wise variation large | layer-wise α schedule | report layer-wise schedule |

The decision lives in the slope of C2's log–log plot and in the
heterogeneity of C5.

## Compute budget reference

Per run (124M, 50k iters, block_size=1024):

| Hardware | Wall clock | Tokens/sec | Notes |
|---|---|---|---|
| 1× A100 80GB | ~12 h | ~35k | bf16, batch_size=8, grad_accum=4 |
| 4× A100 80GB DDP | ~3.5 h | ~140k | same per-GPU batch, world batch ×4 |
| 8× A100 80GB DDP | ~2 h | ~280k | |
| 1× H100 80GB | ~6 h | ~70k | |

The profiler adds ≈ 30 measurements × 48 matrices × ~50 ms each ≈
~70 s total per run — negligible compared to training time.

## Reproducibility notes

- `seed` controls model init, batch sampling RNG, and dropout.
- DDP runs get per-rank-offset seeds so different ranks see different
  data (standard) but the model weights start identical.
- The profiler is rank-0 only — the optimizer state is identical
  across DDP replicas, so probing once is correct.
- All measurements are done with `torch.no_grad()` and on a copy
  promoted to fp32, so they are insensitive to the training dtype.

## Caveats

1. The fallback second-moment EMA used when running vanilla Muon
   (configs/124M_muon_seed0.yaml) is computed by the profiler, not by
   the optimizer — so it is *consistent across runs* but does not
   match what a separate Muon² optimizer would compute exactly. This
   is fine for the comparison we care about (S̃_t spectrum vs M_t
   spectrum) but should be flagged in the paper.
2. Top-K=100 SVD truncates the tail. `stable_rank` does not depend on
   K (it uses exact ‖M‖_F and the top singular value), so Plot C2 is
   robust. `eps_rank_001` may saturate at 100 for rank-rich matrices;
   if you see a lot of `eps_rank_01 == 100` in late training, increase
   `K_TOP` in `profiler.py`.
3. The Muon implementation here is a minimal single-file version, not
   the Moonshot / Microsoft reference. Spectrum-level conclusions
   should match because the NS polynomial and pre-scaling are
   identical, but absolute training curves may differ slightly.

## Citation

If this code helps your work, please cite the EF21-Muon²-Dion paper
draft and the underlying papers it builds on (Muon, Muon², Dion2,
EF21-Muon).
