"""
Analyze rank_log.jsonl files from one or more training runs.

Produces Plots C1-C5 described in the experiment design:
    C1  stable rank vs training step          (per matrix type, mean+/-std over layers and seeds)
    C2  stable rank vs matrix shorter dim m   (across model sizes, log-log)
    C3  singular value spectrum at fixed step (top-K, log-log)
    C4  effective rank: M_t vs S_tilde_t      (preconditioning effect)
    C5  layer x matrix-kind heatmap of late-training stable rank

Usage:
    python scripts/analyze.py \\
        --run-dir runs/124M_muon2_seed0 runs/124M_muon2_seed1 runs/124M_muon2_seed2 \\
        --out-dir plots/124M_muon2

Multiple --run-dir flags = pool seeds for averaging.
For Plot C2 across model sizes, run with --extra-run-dir for each
additional model size, separately.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rank_profiler.model import classify_layer


# Visual style
MATRIX_COLORS = {'G': '#1f77b4', 'M': '#2ca02c', 'S_tilde': '#d62728'}
MATRIX_LABELS = {'G': r'$G_t$ (raw gradient)',
                 'M': r'$M_t$ (Muon momentum)',
                 'S_tilde': r'$\widetilde{S}_t$ (Muon$^2$ preconditioned)'}
KIND_ORDER = ['attn_qkv', 'attn_proj', 'mlp_fc', 'mlp_proj']
KIND_LABELS = {'attn_qkv': 'attn QKV', 'attn_proj': 'attn proj',
               'mlp_fc': 'mlp fc', 'mlp_proj': 'mlp proj',
               'wte': 'wte', 'wpe': 'wpe', 'ln': 'ln', 'other': 'other'}


# ---------- Loading ----------


def load_runs(run_dirs: list[str]) -> list[dict]:
    records = []
    for d in run_dirs:
        path = os.path.join(d, 'rank_log.jsonl')
        if not os.path.exists(path):
            print(f'[WARN] no rank_log.jsonl in {d}; skipping')
            continue
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                # attach layer kind
                kind, idx = classify_layer(r['layer_name'])
                r['kind'] = kind
                r['layer_idx'] = idx if idx is not None else -1
                r['run_dir'] = d
                records.append(r)
    print(f'[INFO] Loaded {len(records)} records from {len(run_dirs)} runs')
    return records


# ---------- Plot C1: stable rank vs step ----------


def plot_c1_stable_rank_vs_step(records: list[dict], out_path: str,
                                kinds: Optional[list[str]] = None) -> None:
    if kinds is None:
        kinds = KIND_ORDER

    fig, axes = plt.subplots(1, len(kinds), figsize=(4 * len(kinds), 4),
                             sharey=True)
    if len(kinds) == 1:
        axes = [axes]

    for ax, kind in zip(axes, kinds):
        for mt in ('G', 'M', 'S_tilde'):
            # Filter
            rs = [r for r in records if r['kind'] == kind and r['matrix_type'] == mt]
            if not rs:
                continue
            # Group by (step, seed) to average over layers within a seed,
            # then aggregate across seeds.
            by_step_seed = defaultdict(list)
            for r in rs:
                by_step_seed[(r['step'], r['seed'])].append(r['stable_rank'])
            # Per-step-seed mean
            per_seed = defaultdict(list)
            for (step, seed), vals in by_step_seed.items():
                per_seed[step].append(np.mean(vals))

            steps = sorted(per_seed.keys())
            means = np.array([np.mean(per_seed[s]) for s in steps])
            stds = np.array([np.std(per_seed[s]) for s in steps])

            ax.plot(steps, means, label=MATRIX_LABELS[mt],
                    color=MATRIX_COLORS[mt], marker='o', markersize=3, lw=1.5)
            if (stds > 0).any():
                ax.fill_between(steps, means - stds, means + stds,
                                color=MATRIX_COLORS[mt], alpha=0.15)
        ax.set_xscale('log')
        ax.set_xlabel('training step')
        ax.set_title(KIND_LABELS.get(kind, kind))
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel('stable rank')
    axes[-1].legend(loc='best', fontsize=8)
    plt.suptitle('Plot C1: Stable rank vs training step (per matrix kind)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Wrote {out_path}')


# ---------- Plot C2: stable rank vs m (across model sizes) ----------


def plot_c2_rank_vs_m(records_by_size: dict[str, list[dict]], out_path: str,
                      late_step_frac: float = 0.7) -> None:
    """For each model size, take the late-training stable rank averaged
    over (kind, layer_idx, seed) and plot vs the matrix's shorter dim m."""
    fig, ax = plt.subplots(figsize=(7, 5))

    for size, recs in records_by_size.items():
        # Determine "late step" for this run pool
        max_step = max(r['step'] for r in recs)
        thresh = late_step_frac * max_step

        # Aggregate by (m, kind) using S_tilde only (since this is what
        # the selector sees in EF21-Muon^2-Dion).
        by_m = defaultdict(list)
        for r in recs:
            if r['matrix_type'] != 'S_tilde':
                continue
            if r['step'] < thresh:
                continue
            by_m[r['shape_short']].append(r['stable_rank'])

        ms = sorted(by_m.keys())
        if not ms:
            continue
        means = np.array([np.mean(by_m[m]) for m in ms])
        ax.plot(ms, means, marker='o', label=f'model {size}')

    # Reference lines
    if records_by_size:
        m_min = min(min(r['shape_short'] for r in recs) for recs in records_by_size.values())
        m_max = max(max(r['shape_short'] for r in recs) for recs in records_by_size.values())
        m_ref = np.geomspace(m_min, m_max, 30)
        # Anchor reference lines to the median of plotted means
        all_means = []
        for recs in records_by_size.values():
            for r in recs:
                if r['matrix_type'] == 'S_tilde':
                    all_means.append(r['stable_rank'])
        if all_means:
            anchor_y = np.median(all_means)
            anchor_m = (m_min * m_max) ** 0.5
            ax.plot(m_ref, anchor_y * (m_ref / anchor_m), '--', color='gray',
                    alpha=0.5, label=r'reference $r \propto m$')
            ax.plot(m_ref, anchor_y * (m_ref / anchor_m) ** 0.5, ':', color='gray',
                    alpha=0.5, label=r'reference $r \propto \sqrt{m}$')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'shorter matrix dim $m$')
    ax.set_ylabel(r'stable rank of $\widetilde{S}_t$ (late training)')
    ax.set_title('Plot C2: How stable rank scales with matrix size')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Wrote {out_path}')


# ---------- Plot C3: singular value spectrum ----------


def plot_c3_spectrum(records: list[dict], out_path: str,
                     target_step: Optional[int] = None,
                     kinds: Optional[list[str]] = None) -> None:
    if kinds is None:
        kinds = KIND_ORDER
    if target_step is None:
        steps = [r['step'] for r in records]
        target_step = sorted(set(steps))[len(set(steps)) * 7 // 10]   # 70th percentile step

    fig, axes = plt.subplots(1, len(kinds), figsize=(4 * len(kinds), 4))
    if len(kinds) == 1:
        axes = [axes]

    for ax, kind in zip(axes, kinds):
        for mt in ('G', 'M', 'S_tilde'):
            rs = [r for r in records if r['kind'] == kind
                  and r['matrix_type'] == mt and r['step'] == target_step]
            if not rs:
                continue
            # Average top-K spectra across layers and seeds (after
            # normalizing each by its sigma_1).
            normalized_specs = []
            for r in rs:
                s = np.array(r['sigma_topk'])
                if len(s) == 0 or s[0] == 0:
                    continue
                normalized_specs.append(s / s[0])
            if not normalized_specs:
                continue
            # Truncate to common length
            min_len = min(len(s) for s in normalized_specs)
            stacked = np.stack([s[:min_len] for s in normalized_specs])
            mean = stacked.mean(axis=0)
            ax.plot(np.arange(1, min_len + 1), mean,
                    label=MATRIX_LABELS[mt], color=MATRIX_COLORS[mt], lw=1.5)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'singular value index $i$')
        ax.set_title(KIND_LABELS.get(kind, kind))
        ax.grid(True, which='both', alpha=0.3)

    axes[0].set_ylabel(r'$\sigma_i / \sigma_1$ (avg over layers, seeds)')
    axes[-1].legend(loc='best', fontsize=8)
    plt.suptitle(f'Plot C3: Singular value spectrum at step {target_step}')
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Wrote {out_path}')


# ---------- Plot C4: M vs S_tilde directly ----------


def plot_c4_precond_effect(records: list[dict], out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    metrics = ('stable_rank', 'eff_rank_topk', 'eps_rank_01')
    titles = ('stable rank', 'entropy-based effective rank',
              r'$\epsilon$-rank at $\epsilon = 0.1$')

    for ax, metric, title in zip(axes, metrics, titles):
        # For each (layer_name, seed, step), get M and S_tilde values.
        keyed = defaultdict(dict)
        for r in records:
            k = (r['layer_name'], r['seed'], r['step'])
            keyed[k][r['matrix_type']] = r[metric]
        xs, ys = [], []
        for k, mts in keyed.items():
            if 'M' in mts and 'S_tilde' in mts:
                xs.append(mts['M'])
                ys.append(mts['S_tilde'])
        if not xs:
            ax.text(0.5, 0.5, 'no matched M/S_tilde pairs',
                    transform=ax.transAxes, ha='center')
            continue
        xs = np.array(xs); ys = np.array(ys)
        ax.scatter(xs, ys, s=8, alpha=0.4, color='tab:purple')
        lo = min(xs.min(), ys.min()) * 0.9
        hi = max(xs.max(), ys.max()) * 1.1
        ax.plot([lo, hi], [lo, hi], '--', color='gray', label='y = x')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel(f'{title} of $M_t$')
        ax.set_ylabel(f'{title} of $\\widetilde{{S}}_t$')
        ax.set_title(title)
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(loc='best', fontsize=8)
        # Compute median ratio
        ratios = ys / np.maximum(xs, 1e-12)
        ax.text(0.05, 0.95, f'median S_tilde/M = {np.median(ratios):.2f}x',
                transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    plt.suptitle(r'Plot C4: How Muon$^2$ preconditioning changes effective rank')
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Wrote {out_path}')


# ---------- Plot C5: layer x kind heatmap ----------


def plot_c5_heatmap(records: list[dict], out_path: str,
                    late_step_frac: float = 0.7,
                    matrix_type: str = 'S_tilde') -> None:
    rs = [r for r in records if r['matrix_type'] == matrix_type
          and r['layer_idx'] >= 0]   # transformer blocks only
    if not rs:
        print(f'[WARN] no transformer-block records for {matrix_type}')
        return
    max_step = max(r['step'] for r in rs)
    thresh = late_step_frac * max_step
    rs = [r for r in rs if r['step'] >= thresh]

    layers = sorted(set(r['layer_idx'] for r in rs))
    kinds = [k for k in KIND_ORDER if any(r['kind'] == k for r in rs)]
    grid = np.full((len(kinds), len(layers)), np.nan)
    for i, k in enumerate(kinds):
        for j, l in enumerate(layers):
            vals = [r['stable_rank'] for r in rs
                    if r['kind'] == k and r['layer_idx'] == l]
            if vals:
                grid[i, j] = np.mean(vals)

    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(layers)), 3 + 0.4 * len(kinds)))
    im = ax.imshow(grid, aspect='auto', cmap='viridis')
    ax.set_xticks(np.arange(len(layers))); ax.set_xticklabels(layers)
    ax.set_yticks(np.arange(len(kinds)))
    ax.set_yticklabels([KIND_LABELS[k] for k in kinds])
    ax.set_xlabel('layer index'); ax.set_ylabel('matrix kind')
    ax.set_title(f'Plot C5: late-training stable rank of {matrix_type} '
                 f'(layer x kind, last {int((1-late_step_frac)*100)}% of training)')

    # Annotate
    for i in range(len(kinds)):
        for j in range(len(layers)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f'{grid[i, j]:.1f}',
                        ha='center', va='center',
                        color='white' if grid[i, j] < np.nanmean(grid) else 'black',
                        fontsize=8)
    plt.colorbar(im, ax=ax, label='stable rank')
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Wrote {out_path}')


# ---------- Summary statistics ----------


def print_summary(records: list[dict]) -> None:
    print('\n=== Summary ===')
    seeds = sorted(set(r['seed'] for r in records))
    sizes = sorted(set(r['model_size'] for r in records))
    print(f'Seeds: {seeds}')
    print(f'Model sizes: {sizes}')
    print(f'Total records: {len(records)}')
    print(f'Distinct matrices: {len(set((r["layer_name"], r["matrix_type"]) for r in records))}')
    print(f'Steps logged (per seed): '
          f'{sorted(set(r["step"] for r in records if r["seed"] == seeds[0]))[:5]}'
          f' ... {sorted(set(r["step"] for r in records if r["seed"] == seeds[0]))[-3:]}')
    # Rank ranges
    print('\nLate-training stable rank, by matrix type (S_tilde, attn QKV):')
    max_step = max(r['step'] for r in records)
    thresh = 0.7 * max_step
    for mt in ('G', 'M', 'S_tilde'):
        vals = [r['stable_rank'] for r in records
                if r['matrix_type'] == mt and r['kind'] == 'attn_qkv'
                and r['step'] >= thresh]
        if vals:
            print(f'  {mt:10s}: median={np.median(vals):.1f}  '
                  f'p10={np.percentile(vals,10):.1f}  '
                  f'p90={np.percentile(vals,90):.1f}  '
                  f'(n={len(vals)})')


# ---------- Main ----------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', nargs='+', required=True,
                    help='One or more run directories to pool')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--extra-run-dir', nargs='*', default=[],
                    help='Additional run dirs from OTHER model sizes for Plot C2')
    ap.add_argument('--target-step', type=int, default=None,
                    help='Target step for Plot C3 (default: 70th percentile)')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    records = load_runs(args.run_dir)
    print_summary(records)

    plot_c1_stable_rank_vs_step(records, os.path.join(args.out_dir, 'C1_stable_rank_vs_step.png'))
    plot_c3_spectrum(records, os.path.join(args.out_dir, 'C3_spectrum.png'),
                     target_step=args.target_step)
    plot_c4_precond_effect(records, os.path.join(args.out_dir, 'C4_precond_effect.png'))
    plot_c5_heatmap(records, os.path.join(args.out_dir, 'C5_heatmap.png'))

    # Plot C2 needs records grouped by model size.
    by_size = {records[0]['model_size']: records} if records else {}
    for d in args.extra_run_dir:
        extra = load_runs([d])
        if extra:
            by_size[extra[0]['model_size']] = extra
    if len(by_size) >= 1:
        plot_c2_rank_vs_m(by_size, os.path.join(args.out_dir, 'C2_rank_vs_m.png'))


if __name__ == '__main__':
    main()
