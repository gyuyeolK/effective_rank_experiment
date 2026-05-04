"""
verdict.py — automatic scenario classification for the (C) experiment.

Reads rank_log.jsonl files and reports:
  1) Which scenario (A–E) the data falls into.
  2) The implied lemma sample complexity for typical α values.
  3) Whether the lemma is "live" (applicable in practice) or vacuous.

Usage:
    python scripts/verdict.py \\
        --runs runs/124M_muon2_seed0 runs/124M_muon2_seed1 runs/124M_muon2_seed2 \\
        --out runs/_verdict.json

The thresholds below encode our pre-registered decision rules from
the experiment design. Tweak them in this file (and document the
change in the paper) if you want different scenario boundaries.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rank_profiler.model import classify_layer


# ----- Scenario thresholds (pre-registered) -----

# Plot C1: time-variation
TIME_RATIO_THRESHOLD = 2.0       # max/min stable rank > this -> Scenario D
# Plot C5: layer heterogeneity
LAYER_CV_THRESHOLD = 0.5         # CV of layer means > this -> Scenario E
# Plot C2 slope: r ~ m^c
SLOPE_LOW = 0.5                  # c < this -> Scenario A
SLOPE_HIGH = 1.0                 # c >= this -> Scenario C


def load(run_dirs: list[str]) -> list[dict]:
    out = []
    for d in run_dirs:
        p = os.path.join(d, 'rank_log.jsonl')
        if not os.path.exists(p):
            print(f'[WARN] no rank_log.jsonl in {d}', file=sys.stderr)
            continue
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                kind, idx = classify_layer(r['layer_name'])
                r['kind'] = kind
                r['layer_idx'] = idx if idx is not None else -1
                out.append(r)
    return out


def classify(records: list[dict], extra_size_records: dict[str, list[dict]] = None
             ) -> dict:
    extra_size_records = extra_size_records or {}
    s_tilde = [r for r in records if r['matrix_type'] == 'S_tilde']
    if not s_tilde:
        return {'verdict': 'NO_DATA', 'reason': 'no S_tilde records found'}

    max_step = max(r['step'] for r in s_tilde)
    early = [r for r in s_tilde if r['step'] <= max_step // 10]
    late = [r for r in s_tilde if r['step'] >= max_step * 7 // 10]

    out: dict = {}

    # ---- Time variation (Scenario D check) ----
    by_kind = defaultdict(lambda: defaultdict(list))
    for r in s_tilde:
        by_kind[r['kind']][r['step']].append(r['stable_rank'])
    time_ratios = []
    for kind, by_step in by_kind.items():
        steps = sorted(by_step.keys())
        if len(steps) < 4:
            continue
        means = np.array([np.mean(by_step[s]) for s in steps])
        if means.min() > 0:
            time_ratios.append(means.max() / means.min())
    out['time_max_min_ratio'] = float(np.median(time_ratios)) if time_ratios else None

    # ---- Layer heterogeneity (Scenario E check) ----
    late_by_layer = defaultdict(list)
    for r in late:
        if r['layer_idx'] >= 0:   # transformer block params only
            late_by_layer[(r['kind'], r['layer_idx'])].append(r['stable_rank'])
    layer_means = np.array([np.mean(v) for v in late_by_layer.values() if v])
    if len(layer_means) > 1 and layer_means.mean() > 0:
        out['layer_cv'] = float(layer_means.std() / layer_means.mean())
    else:
        out['layer_cv'] = None

    # ---- Late-training stable rank summary ----
    late_vals_by_kind = defaultdict(list)
    for r in late:
        late_vals_by_kind[r['kind']].append((r['shape_short'], r['stable_rank']))
    out['late_stable_rank_by_kind'] = {
        k: {'median': float(np.median([sr for _, sr in v])),
            'p10': float(np.percentile([sr for _, sr in v], 10)),
            'p90': float(np.percentile([sr for _, sr in v], 90)),
            'm_range': [int(min(m for m, _ in v)), int(max(m for m, _ in v))],
            'n': len(v)}
        for k, v in late_vals_by_kind.items()
    }

    # ---- Slope estimate r ~ m^c (Scenario A/B/C) ----
    pairs = []
    for r in late:
        if r['stable_rank'] > 0:
            pairs.append((r['shape_short'], r['stable_rank']))
    # Add multi-size records, also late only
    for size, recs in extra_size_records.items():
        rs = [r for r in recs if r['matrix_type'] == 'S_tilde']
        if not rs:
            continue
        ms = max(r['step'] for r in rs)
        late2 = [r for r in rs if r['step'] >= ms * 7 // 10 and r['stable_rank'] > 0]
        for r in late2:
            pairs.append((r['shape_short'], r['stable_rank']))

    if len(pairs) >= 4 and len(set(m for m, _ in pairs)) >= 2:
        ms = np.array([m for m, _ in pairs], dtype=float)
        rs = np.array([r for _, r in pairs], dtype=float)
        c, log_a = np.polyfit(np.log(ms), np.log(rs), 1)
        out['scaling_slope_c'] = float(c)
        out['scaling_intercept_a'] = float(np.exp(log_a))
    else:
        out['scaling_slope_c'] = None

    # ---- Scenario assignment ----
    reasons = []
    primary = 'B'   # default
    if out['scaling_slope_c'] is None:
        reasons.append('insufficient size variation; cannot estimate slope')
        primary = 'B-uncertain'
    else:
        c = out['scaling_slope_c']
        if c < SLOPE_LOW:
            primary = 'A'
            reasons.append(f'slope c = {c:.2f} < {SLOPE_LOW}: rank scales sub-sqrt(m)')
        elif c >= SLOPE_HIGH:
            primary = 'C'
            reasons.append(f'slope c = {c:.2f} >= {SLOPE_HIGH}: rank near linear in m')
        else:
            primary = 'B'
            reasons.append(f'slope c = {c:.2f}: rank between sqrt(m) and m')

    if out['time_max_min_ratio'] is not None and out['time_max_min_ratio'] > TIME_RATIO_THRESHOLD:
        reasons.append(f'time-variation ratio {out["time_max_min_ratio"]:.2f} '
                       f'> {TIME_RATIO_THRESHOLD}: also Scenario D')
        primary = primary + '+D'
    if out['layer_cv'] is not None and out['layer_cv'] > LAYER_CV_THRESHOLD:
        reasons.append(f'layer CV {out["layer_cv"]:.2f} > {LAYER_CV_THRESHOLD}: '
                       f'also Scenario E')
        primary = primary + '+E'

    out['scenario'] = primary
    out['reasons'] = reasons

    # ---- Implied lemma sample complexity ----
    # Lemma: alpha m >= C * r * log(r/delta) / eps^2
    # Take r = median late S_tilde stable rank for attn_qkv (a representative kind)
    # m = its shorter dim; assume eps = 0.1, delta = 0.01, C = 16 (loose).
    qkv_late = late_vals_by_kind.get('attn_qkv', [])
    if qkv_late:
        r_med = float(np.median([sr for _, sr in qkv_late]))
        m_med = int(np.median([m for m, _ in qkv_late]))
        eps = 0.1; delta = 0.01; C_const = 16
        rhs = C_const * r_med * np.log(max(2, r_med / delta)) / eps**2
        alpha_min = rhs / m_med
        out['implied_alpha_min_for_qkv'] = {
            'r_stable_median': r_med, 'm': m_med,
            'eps': eps, 'delta': delta, 'C': C_const,
            'alpha_min': float(alpha_min),
            'lemma_live': bool(alpha_min < 1.0),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--extra-size-runs', nargs='*', default=[])
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    main_records = load(args.runs)
    extra: dict[str, list[dict]] = {}
    for d in args.extra_size_runs:
        recs = load([d])
        if recs:
            extra[recs[0]['model_size']] = recs

    verdict = classify(main_records, extra_size_records=extra)
    txt = json.dumps(verdict, indent=2)
    print(txt)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(txt)
        print(f'\n[INFO] Wrote {args.out}')


if __name__ == '__main__':
    main()
