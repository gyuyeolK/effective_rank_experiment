"""
Minimal Muon optimizer implementation for the rank-profiling experiment.

This is *not* meant to compete with reference implementations. It is the
simplest possible Muon that:
  - applies orthogonalization via Newton-Schulz on 2D parameters,
  - keeps a momentum buffer that the rank profiler can read,
  - is hybrid-friendly (1D params and embedding/lm_head go to AdamW).

For the (C) measurement experiment, what matters is:
  1) the momentum buffer M_t exists and is exposed in optimizer state
     under the key 'momentum_buffer';
  2) optionally a second-moment buffer (Muon^2 mode) exists under
     'exp_avg_sq'; the profiler picks both up.

References:
  - Jordan et al. 2024 (Muon: An optimizer for hidden layers).
  - Liu et al. 2025 (Muon is Scalable for LLM Training): weight decay,
    per-parameter update RMS scaling.
  - Liu et al. 2026 (Muon^2): adaptive second-moment preconditioning
    BEFORE Newton-Schulz.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch.optim.optimizer import Optimizer


# Newton-Schulz polynomial coefficients used by Jordan et al. (2024).
# These map singular values roughly into [1 - eps, 1 + eps].
NS_COEFFS = (3.4445, -4.7750, 2.0315)


@torch.no_grad()
def newton_schulz(M: torch.Tensor, n_iter: int = 5,
                  coeffs: tuple = NS_COEFFS) -> torch.Tensor:
    """
    Approximate the polar factor of M via Horner-style Newton-Schulz.
    Assumes the shorter dimension is the first one.

    Returns a matrix with the same shape as M and singular values close
    to 1.
    """
    a, b, c = coeffs
    if M.numel() == 0:
        return M
    transposed = False
    if M.shape[0] > M.shape[1]:
        M = M.T
        transposed = True

    # Frobenius pre-scaling for numerical stability.
    fro = M.norm()
    if fro < 1e-30:
        return M.T if transposed else M
    X = M / max(1.0, fro.item())
    X = X.to(torch.float32)

    for _ in range(n_iter):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    return X.T if transposed else X


class Muon(Optimizer):
    """
    Hybrid optimizer:
      - 2D params with both dims >= min_orthogonalize_dim    -> Muon update
      - everything else                                       -> AdamW

    Key options:
      muon_squared (bool): if True, divide momentum by sqrt(V)+eps before
        Newton-Schulz (Liu et al. 2026).
      ns_steps (int): Newton-Schulz iteration count.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        beta2: float = 0.95,
        eps: float = 1e-8,
        muon_squared: bool = False,
        adamw_lr: float = 3e-4,
        adamw_betas: tuple = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 0.01,
        min_orthogonalize_dim: int = 2,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            beta2=beta2,
            eps=eps,
            muon_squared=muon_squared,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            adamw_weight_decay=adamw_weight_decay,
            min_orthogonalize_dim=min_orthogonalize_dim,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _is_muon_param(p: torch.Tensor, min_dim: int) -> bool:
        return p.ndim == 2 and min(p.shape) >= min_dim

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None

        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            wd = group['weight_decay']
            ns_steps = group['ns_steps']
            beta2 = group['beta2']
            eps = group['eps']
            muon_sq = group['muon_squared']
            min_dim = group['min_orthogonalize_dim']

            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['momentum_buffer'] = torch.zeros_like(p)
                    if muon_sq or not self._is_muon_param(p, min_dim):
                        state['exp_avg_sq'] = torch.zeros_like(p)
                    if not self._is_muon_param(p, min_dim):
                        state['exp_avg'] = torch.zeros_like(p)

                state['step'] += 1
                step_idx = state['step']

                if self._is_muon_param(p, min_dim):
                    # ----- Muon path -----
                    buf = state['momentum_buffer']
                    buf.mul_(momentum).add_(g)
                    update = buf

                    if muon_sq:
                        v = state['exp_avg_sq']
                        v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                        update = buf / (v.sqrt() + eps)

                    O = newton_schulz(update, n_iter=ns_steps)

                    # Per-parameter update scaling: scale by sqrt(out/in)
                    # following the Moonshot/Bernstein recommendation.
                    out_dim, in_dim = p.shape[0], p.shape[1]
                    scale = math.sqrt(max(1, out_dim) / max(1, in_dim))

                    if wd != 0:
                        p.mul_(1 - lr * wd)
                    p.add_(O.to(p.dtype), alpha=-lr * scale)
                else:
                    # ----- AdamW path -----
                    a_lr = group['adamw_lr']
                    b1, b2 = group['adamw_betas']
                    a_eps = group['adamw_eps']
                    a_wd = group['adamw_weight_decay']

                    m = state['exp_avg']
                    v = state['exp_avg_sq']
                    m.mul_(b1).add_(g, alpha=1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)

                    bias1 = 1 - b1 ** step_idx
                    bias2 = 1 - b2 ** step_idx
                    m_hat = m / bias1
                    v_hat = v / bias2

                    if a_wd != 0:
                        p.mul_(1 - a_lr * a_wd)
                    p.addcdiv_(m_hat, v_hat.sqrt() + a_eps, value=-a_lr)

        return loss


# ------------------------ Smoke test ------------------------------------


if __name__ == '__main__':
    torch.manual_seed(0)
    import torch.nn as nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 256, bias=True)   # 2D + bias
            self.ln  = nn.LayerNorm(256)
            self.fc2 = nn.Linear(256, 64, bias=False)  # 2D
        def forward(self, x):
            return self.fc2(self.ln(torch.relu(self.fc1(x))))

    model = Tiny()
    opt = Muon(model.parameters(), lr=0.02, ns_steps=3, muon_squared=True)

    for step in range(5):
        x = torch.randn(8, 64)
        loss = (model(x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f'step {step}: loss={loss.item():.6f}')

    # Check we have momentum and second-moment buffers where we expect.
    for name, p in model.named_parameters():
        st = opt.state[p]
        keys = sorted(st.keys()) if st else []
        print(f'{name:30s}  shape={tuple(p.shape)}  state_keys={keys}')
