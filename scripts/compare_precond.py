"""
Compare Muon (no preconditioning) vs Muon^2 (preconditioned) runs.

This produces an explicit visualization of how Muon^2's input
preconditioning changes the spectrum of the matrix that goes into NS.
The result determines whether the lemma's `r` should be measured on
Muon's M_t (Dion2 setup) or Muon^2's S_tilde_t (our EF21-Muon^2-Dion
setup).

Usage:
    python scripts/compare_precond.py \\
        --muon2-runs runs/124M_muon2_seed0 runs/124M_muon2_seed1 \\
        --muon-runs  runs/124M_muon_seed0 \\
        --out-dir plots/124M_compare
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
from scripts.analyze import (
    load_runs, KIND_ORDER, KIND_LABELS,
)


def plot_precond_paired(muon2: list[dict], muon: list[dict],
                        out_path: str) -> None:
    """For each layer-step pair present in both, compare:
        Muon^2 S_tilde stable rank
        Muon  M       stable rank

    These are the matrices that respectively enter NS in Muon^2 and Muon.
    """
    fig, axes = plt.subplots(1, len(KIND_ORDER), figsize=(4 * len(KIND_ORDER), 4))

    for ax, kind in zip(axes, KIND_ORDER):
        # Aggregate by step
        muon2_by_step = defaultdict(list)
        muon_by_step = defaultdict(list)
        for r in muon2:
            if r['kind'] == kind and r['matrix_type'] == 'S_tilde':
                muon2_by_step[r['step']].append(r['stable_rank'])
        for r in muon:
            if r['kind'] == kind and r['matrix_type'] == 'M':
                muon_by_step[r['step']].append(r['stable_rank'])

        common = sorted(set(muon2_by_step.keys()) & set(muon_by_step.keys()))
        if not common:
            ax.text(0.5, 0.5, 'no common steps', transform=ax.transAxes, ha='center')
            continue

        m2 = np.array([np.mean(muon2_by_step[s]) for s in common])
        m1 = np.array([np.mean(muon_by_step[s]) for s in common])

        ax.plot(common, m1, 'o-', label=r'Muon $M_t$', color='tab:green', lw=1.5, ms=4)
        ax.plot(common, m2, 'o-', label=r'Muon$^2$ $\widetilde{S}_t$',
                color='tab:red', lw=1.5, ms=4)
        ax.set_xscale('log')
        ax.set_xlabel('training step')
        ax.set_title(KIND_LABELS.get(kind, kind))
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel('stable rank (NS input matrix)')
    axes[-1].legend(loc='best', fontsize=9)
    plt.suptitle('NS input stable rank: Muon vs Muon$^2$')
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Wrote {out_path}')


def plot_precond_spectra(muon2: list[dict], muon: list[dict],
                         out_path: str, target_step: Optional[int] = None) -> None:
    """Side-by-side singular value spectra of NS inputs."""
    if target_step is None:
        steps_m2 = set(r['step'] for r in muon2)
        steps_m = set(r['step'] for r in muon)
        common = sorted(steps_m2 & steps_m)
        target_step = common[len(common) * 7 // 10] if common else None
    if target_step is None:
        print('[WARN] no common steps; skipping spectra plot')
        return

    fig, axes = plt.subplots(1, len(KIND_ORDER), figsize=(4 * len(KIND_ORDER), 4))

    for ax, kind in zip(axes, KIND_ORDER):
        # Pull S_tilde from muon2 and M from muon at target step
        s_m2 = _avg_normalized_spectrum(
            [r for r in muon2 if r['kind'] == kind and r['matrix_type'] == 'S_tilde' and r['step'] == target_step]
        )
        s_m1 = _avg_normalized_spectrum(
            [r for r in muon if r['kind'] == kind and r['matrix_type'] == 'M' and r['step'] == target_step]
        )

        if s_m1 is not None:
            ax.plot(np.arange(1, len(s_m1) + 1), s_m1, color='tab:green',
                    label=r'Muon $M_t$', lw=1.5)
        if s_m2 is not None:
            ax.plot(np.arange(1, len(s_m2) + 1), s_m2, color='tab:red',
                    label=r'Muon$^2$ $\widetilde{S}_t$', lw=1.5)

        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel(r'singular value index $i$')
        ax.set_title(KIND_LABELS.get(kind, kind))
        ax.grid(True, which='both', alpha=0.3)

    axes[0].set_ylabel(r'$\sigma_i / \sigma_1$')
    axes[-1].legend(loc='best', fontsize=9)
    plt.suptitle(f'NS input spectra at step {target_step}')
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Wrote {out_path}')


def _avg_normalized_spectrum(records: list[dict]) -> Optional[np.ndarray]:
    specs = []
    for r in records:
        s = np.array(r['sigma_topk'])
        if len(s) == 0 or s[0] == 0:
            continue
        specs.append(s / s[0])
    if not specs:
        return None
    min_len = min(len(s) for s in specs)
    return np.stack([s[:min_len] for s in specs]).mean(axis=0)


def plot_dead_zone_fraction(muon2: list[dict], muon: list[dict],
                            out_path: str) -> None:
    """
    Following Muon^2 paper Figure 1d, plot the fraction of singular
    values below a threshold ('dead zone') over training.
    Threshold here = 0.001 of sigma_1. Higher = harder for NS.
    """
    fig, axes = plt.subplots(1, len(KIND_ORDER), figsize=(4 * len(KIND_ORDER), 4))

    def dead_frac_at_step(records, step, kind, mt):
        rs = [r for r in records if r['kind'] == kind
              and r['matrix_type'] == mt and r['step'] == step]
        if not rs:
            return np.nan
        fracs = []
        for r in rs:
            s = np.array(r['sigma_topk'])
            if len(s) == 0 or s[0] == 0:
                continue
            # Fraction of top-K singular values that are < 0.001 * sigma_1
            in_dead = (s < 0.001 * s[0]).sum()
            fracs.append(in_dead / len(s))
        return np.mean(fracs) if fracs else np.nan

    for ax, kind in zip(axes, KIND_ORDER):
        steps_m2 = sorted(set(r['step'] for r in muon2))
        steps_m = sorted(set(r['step'] for r in muon))
        m2_fracs = [dead_frac_at_step(muon2, s, kind, 'S_tilde') for s in steps_m2]
        m_fracs = [dead_frac_at_step(muon, s, kind, 'M') for s in steps_m]

        ax.plot(steps_m, m_fracs, 'o-', color='tab:green',
                label=r'Muon $M_t$', lw=1.5, ms=4)
        ax.plot(steps_m2, m2_fracs, 'o-', color='tab:red',
                label=r'Muon$^2$ $\widetilde{S}_t$', lw=1.5, ms=4)
        ax.set_xscale('log')
        ax.set_xlabel('training step')
        ax.set_title(KIND_LABELS.get(kind, kind))
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)

    axes[0].set_ylabel(r'fraction of $\sigma_i < 0.001 \cdot \sigma_1$ (dead zone)')
    axes[-1].legend(loc='best', fontsize=9)
    plt.suptitle('Dead-zone fraction over training (lower is better)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Wrote {out_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--muon2-runs', nargs='+', required=True)
    ap.add_argument('--muon-runs', nargs='+', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--target-step', type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    muon2 = load_runs(args.muon2_runs)
    muon = load_runs(args.muon_runs)

    plot_precond_paired(muon2, muon,
                        os.path.join(args.out_dir, 'precond_paired_rank.png'))
    plot_precond_spectra(muon2, muon,
                         os.path.join(args.out_dir, 'precond_spectra.png'),
                         target_step=args.target_step)
    plot_dead_zone_fraction(muon2, muon,
                            os.path.join(args.out_dir, 'precond_dead_zone.png'))


if __name__ == '__main__':
    main()
