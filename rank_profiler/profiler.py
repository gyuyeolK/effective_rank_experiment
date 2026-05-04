"""
Rank profiler for NanoGPT optimizer states.

Measures effective rank of three matrix types:
    G_t       : raw stochastic gradient
    M_t       : Muon-style momentum (no preconditioning)
    S_tilde_t : Muon^2-style preconditioned momentum

at three definitions of effective rank:
    stable rank        ||M||_F^2 / ||M||_op^2
    entropy eff. rank  exp(H(p)) where p_i = sigma_i^2 / sum sigma_j^2
    epsilon-rank       |{i : sigma_i >= eps * sigma_1}|

across all 2D parameters of the model, at logarithmically spaced steps.

Design choices:
- Stable rank is computed exactly (||M||_F is a simple sum; ||M||_op via
  randomized power iteration which is essentially exact for our uses).
- Entropy and epsilon ranks use top-k randomized SVD; we record the
  full top-k spectrum so post-hoc analysis can vary k or epsilon.
- All measurement happens after backward and after optimizer.step(),
  on the *next* step's pre-step state. This keeps M_t and V_t aligned
  with the gradient that produced them.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
import torch.nn as nn


# ----------------------------- Data records -----------------------------


@dataclass
class RankRecord:
    """One measurement of one matrix at one step."""
    step: int
    layer_name: str
    matrix_type: str          # 'G', 'M', 'S_tilde'
    shape_short: int          # min(rows, cols) after shorter-dim convention
    shape_long: int           # max(rows, cols)
    fro_norm_sq: float
    op_norm_sq: float
    stable_rank: float
    eff_rank_topk: float
    eps_rank_001: int
    eps_rank_01: int
    sigma_topk: list[float]   # top-k singular values, k = K_TOP
    seed: int = -1
    model_size: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------- Math utilities ---------------------------


def randomized_top_singular_values(
    M: torch.Tensor, k: int, n_oversample: int = 10, n_iter: int = 4
) -> torch.Tensor:
    """
    Top-k singular values of M via randomized SVD.

    Output: tensor of shape (k,) with sigma_1 >= ... >= sigma_k.

    M is assumed to be 2D with M.shape[0] <= M.shape[1] (shorter-dim
    convention). If not, transpose before calling.

    n_oversample, n_iter follow Halko-Martinsson-Tropp recommendations
    for spectra that decay slowly (n_iter >= 2 helps a lot).
    """
    assert M.ndim == 2
    m, n = M.shape
    assert m <= n, "Pass shorter-dim-first matrix"

    k = min(k, m)
    p = min(k + n_oversample, m)

    device = M.device
    dtype = torch.float32  # SVD in fp32 even if M is bf16
    M = M.to(dtype)

    # Random projection on the long axis.
    Omega = torch.randn(n, p, device=device, dtype=dtype)
    Y = M @ Omega                           # m x p

    # Subspace iteration: improves accuracy when spectrum decays slowly.
    for _ in range(n_iter):
        Q, _ = torch.linalg.qr(Y, mode='reduced')
        Z = M.T @ Q                         # n x p
        Q2, _ = torch.linalg.qr(Z, mode='reduced')
        Y = M @ Q2                          # m x p

    Q, _ = torch.linalg.qr(Y, mode='reduced')   # m x p
    B = Q.T @ M                             # p x n
    # Singular values of B equal those of Q B = approximation of M.
    s = torch.linalg.svdvals(B)             # length p
    return s[:k].contiguous()


def operator_norm_power_iteration(
    M: torch.Tensor, n_iter: int = 30, tol: float = 1e-7
) -> float:
    """
    Estimate ||M||_op via power iteration on M^T M.

    Faster than full SVD when we only need the top singular value.
    For double-checking randomized SVD's top value.
    """
    assert M.ndim == 2
    m, n = M.shape
    device = M.device
    dtype = torch.float32
    M = M.to(dtype)

    if m > n:
        M = M.T
        m, n = n, m

    v = torch.randn(n, device=device, dtype=dtype)
    v = v / v.norm()
    sigma_old = 0.0
    for _ in range(n_iter):
        u = M @ v
        sigma = u.norm().item()
        if sigma < 1e-30:
            return 0.0
        u = u / sigma
        v_new = M.T @ u
        v = v_new / v_new.norm()
        if abs(sigma - sigma_old) <= tol * max(sigma, 1.0):
            break
        sigma_old = sigma
    return sigma


# ----------------------------- Matrix extraction ------------------------


def get_2d_param_names(model: nn.Module) -> list[str]:
    """All 2D parameter names. Excludes 1D (LayerNorm, biases) and
    >2D (none in standard NanoGPT)."""
    names = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and p.requires_grad:
            names.append(name)
    return names


def shorter_dim_first(M: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return (M', transposed) where M' has shape[0] <= shape[1]."""
    if M.shape[0] > M.shape[1]:
        return M.T.contiguous(), True
    return M, False


# ----------------------------- Optimizer-state hooks --------------------


class OptimizerStateProbe:
    """
    Wraps an optimizer to expose its momentum and second-moment buffers
    for any 2D parameter, without forcing a particular optimizer impl.

    Supported optimizers (autodetected at register time):
        - AdamW            : exp_avg = momentum, exp_avg_sq = second moment
        - Muon-like        : momentum buffer; no second moment (we synthesize G^2 EMA)
        - Adafactor-like   : factored second moment (we reconstruct)

    For matrix-type extraction, the probe always returns:
        G_t        : the parameter's .grad at probe time
        M_t        : optimizer momentum (or fall back to G if absent)
        V_t        : optimizer second moment (or fall back to G**2 EMA we maintain)
    """

    def __init__(self, optimizer: torch.optim.Optimizer, beta2_fallback: float = 0.95):
        self.optimizer = optimizer
        self.beta2_fb = beta2_fallback

        # Fallback EMA of g^2 maintained per-parameter when the optimizer
        # doesn't expose a second moment (e.g., pure Muon).
        self._fallback_v: dict[int, torch.Tensor] = {}

    def update_fallback(self, param: torch.Tensor) -> None:
        if param.grad is None:
            return
        g = param.grad
        key = id(param)
        if key not in self._fallback_v:
            self._fallback_v[key] = torch.zeros_like(g)
        self._fallback_v[key].mul_(self.beta2_fb).addcmul_(g, g, value=1 - self.beta2_fb)

    def get_momentum(self, param: torch.Tensor) -> Optional[torch.Tensor]:
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if p is param:
                    state = self.optimizer.state.get(p, {})
                    for key in ('momentum_buffer', 'exp_avg', 'm', 'mu'):
                        if key in state:
                            return state[key]
        return None

    def get_second_moment(self, param: torch.Tensor) -> Optional[torch.Tensor]:
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if p is param:
                    state = self.optimizer.state.get(p, {})
                    for key in ('exp_avg_sq', 'v', 'nu'):
                        if key in state:
                            return state[key]
                    # Adafactor-style factored
                    if 'exp_avg_sq_row' in state and 'exp_avg_sq_col' in state:
                        r = state['exp_avg_sq_row']
                        c = state['exp_avg_sq_col']
                        return (r.unsqueeze(-1) * c.unsqueeze(0)) / (r.sum() + 1e-30)
        # fallback
        return self._fallback_v.get(id(param))


# ----------------------------- Profiler ---------------------------------


class RankProfiler:
    """
    Plug-in profiler. Usage:

        profiler = RankProfiler(
            model=model,
            optimizer=optimizer,
            steps_to_log=log_schedule(max_step=50_000, n_log=30),
            output_path='runs/seed0/rank_log.jsonl',
            seed=0,
            model_size='124M',
        )
        # In the training loop, BEFORE optimizer.step():
        profiler.maybe_record(step)
        optimizer.step()
    """

    K_TOP = 100  # how many top singular values to capture
    EPS_VALUES = (0.01, 0.1)  # epsilon-rank thresholds to record

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        steps_to_log: list[int],
        output_path: str,
        seed: int,
        model_size: str,
        beta2_fallback: float = 0.95,
        eps_precond: float = 1e-8,
    ):
        self.model = model
        self.probe = OptimizerStateProbe(optimizer, beta2_fallback=beta2_fallback)
        self.steps_to_log = set(steps_to_log)
        self.output_path = output_path
        self.seed = seed
        self.model_size = model_size
        self.eps_precond = eps_precond

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        # Create/truncate file once.
        open(self.output_path, 'w').close()

        self.param_names = get_2d_param_names(model)
        self._param_by_name = dict(model.named_parameters())

    def update_fallback_states(self) -> None:
        """Call this every step (cheap) so the fallback V is up to date
        even on non-logging steps."""
        for name in self.param_names:
            self.probe.update_fallback(self._param_by_name[name])

    def maybe_record(self, step: int) -> None:
        if step not in self.steps_to_log:
            return
        with torch.no_grad():
            self._record(step)

    def _record(self, step: int) -> None:
        records: list[RankRecord] = []
        for name in self.param_names:
            param = self._param_by_name[name]
            G = param.grad
            if G is None:
                continue
            M = self.probe.get_momentum(param)
            V = self.probe.get_second_moment(param)

            S = (M if M is not None else torch.zeros_like(G)) + G
            if V is not None:
                S_tilde = S / (V.sqrt() + self.eps_precond)
            else:
                S_tilde = S  # if no second moment available, equals S

            for mat_name, mat in (('G', G), ('M', M if M is not None else G * 0),
                                  ('S_tilde', S_tilde)):
                if mat_name == 'M' and M is None:
                    continue  # skip if no momentum exists
                rec = self._measure_one(step, name, mat_name, mat)
                if rec is not None:
                    records.append(rec)

        with open(self.output_path, 'a') as f:
            for r in records:
                f.write(json.dumps(r.to_dict()) + '\n')

    def _measure_one(
        self, step: int, layer_name: str, mat_name: str, M: torch.Tensor
    ) -> Optional[RankRecord]:
        if M.numel() == 0:
            return None
        Mp, _ = shorter_dim_first(M)
        m, n = Mp.shape

        # Frobenius norm: exact, cheap, full precision.
        fro_sq = (Mp.float() ** 2).sum().item()
        if fro_sq == 0.0:
            return RankRecord(
                step=step, layer_name=layer_name, matrix_type=mat_name,
                shape_short=m, shape_long=n,
                fro_norm_sq=0.0, op_norm_sq=0.0,
                stable_rank=0.0, eff_rank_topk=0.0,
                eps_rank_001=0, eps_rank_01=0,
                sigma_topk=[], seed=self.seed, model_size=self.model_size,
            )

        # Top-k randomized SVD.
        k = min(self.K_TOP, m)
        sigma_top = randomized_top_singular_values(Mp, k=k, n_oversample=10, n_iter=4)
        sigma_top = sigma_top.cpu().tolist()

        sigma1 = sigma_top[0]
        op_sq = sigma1 ** 2

        stable_rank = fro_sq / op_sq if op_sq > 0 else 0.0

        # Entropy effective rank from top-k spectrum (an approximation
        # since we miss the tail). Document this in the analysis script.
        s_arr = torch.tensor(sigma_top, dtype=torch.float64)
        s2 = s_arr ** 2
        p = s2 / s2.sum()
        eff_rank = torch.exp(-(p * (p + 1e-30).log()).sum()).item()

        eps_rank_001 = sum(1 for s in sigma_top if s >= 0.01 * sigma1)
        eps_rank_01 = sum(1 for s in sigma_top if s >= 0.1 * sigma1)

        return RankRecord(
            step=step, layer_name=layer_name, matrix_type=mat_name,
            shape_short=m, shape_long=n,
            fro_norm_sq=fro_sq, op_norm_sq=op_sq,
            stable_rank=stable_rank, eff_rank_topk=eff_rank,
            eps_rank_001=eps_rank_001, eps_rank_01=eps_rank_01,
            sigma_topk=sigma_top,
            seed=self.seed, model_size=self.model_size,
        )


# ----------------------------- Schedules --------------------------------


def log_schedule(max_step: int, n_log: int = 30, min_step: int = 1) -> list[int]:
    """Logarithmically spaced measurement steps from min_step to max_step."""
    import numpy as np
    pts = np.unique(np.round(np.geomspace(min_step, max_step, n_log)).astype(int))
    return sorted(set(int(p) for p in pts if p <= max_step))


# ----------------------------- CLI smoke test ---------------------------


if __name__ == '__main__':
    # Smoke test on a tiny synthetic model.
    torch.manual_seed(0)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 256, bias=False)
            self.fc2 = nn.Linear(256, 64, bias=False)
        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    model = Tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    sched = log_schedule(max_step=20, n_log=5, min_step=1)
    print('Logging at steps:', sched)
    prof = RankProfiler(
        model=model, optimizer=opt, steps_to_log=sched,
        output_path='/tmp/_smoke_rank.jsonl', seed=0, model_size='tiny',
    )

    for step in range(1, 21):
        x = torch.randn(8, 64)
        y = model(x).sum()
        opt.zero_grad()
        y.backward()
        prof.update_fallback_states()
        prof.maybe_record(step)
        opt.step()

    with open('/tmp/_smoke_rank.jsonl') as f:
        lines = f.readlines()
    print(f'Wrote {len(lines)} records.')
    print('First record:', lines[0].strip()[:200], '...')
