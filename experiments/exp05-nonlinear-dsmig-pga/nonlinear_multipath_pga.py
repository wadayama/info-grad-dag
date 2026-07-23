#!/usr/bin/env python3
"""
Nonlinear Multipath DAG: Constrained MI Maximization with Score Drift Ablation

Channel model:
    X ~ N(0, I_d)
    Q1 = tanh(W1 X) + Z1    (nonlinear path)
    Q2 = W2 X + Z2          (linear path)
    Y  = Q1 + Q2 + Z3,      Z_i ~ N(0, sigma_i^2 I_m)

Collapsing the independent noises, Y = frontend(X) + Z_eff with
frontend(X) = tanh(W1 X) + W2 X and Z_eff ~ N(0, sigma_eff^2 I_m),
sigma_eff^2 = sigma1^2 + sigma2^2 + sigma3^2. SFB applies directly;
the conditional score is analytic (Gaussian noise) and only the
unconditional score s_Y(y) needs to be learned.

W1, W2: both optimized (init 0) under the joint Frobenius
constraint ||W1||_F^2 + ||W2||_F^2 <= P.

Comparison:
  (A) With score updates (re-train s_Y at each PGA step)
  (B) Without score updates (s_Y trained once at t=0, reused)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sfblib as sfb


# ---------------------------------------------------------------------------
# 0. Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# 1. Config
# ---------------------------------------------------------------------------

@dataclass
class ChannelConfig:
    d: int = 8
    m: int = 8
    sigma1: float = 0.3
    sigma2: float = 0.3
    sigma3: float = 0.3


@dataclass
class PGAConfig:
    step_size: float = 0.05
    iters: int = 50
    P: float = 10.0
    # Score learning
    S_inner: int = 5          # DSM steps per PGA iteration
    B_dsm: int = 4096         # DSM batch size
    lr_score: float = 1e-3
    score_hidden: int = 128
    score_layers: int = 3
    # Gradient estimation
    B_grad: int = 128         # batch for VJP
    # MI evaluation interval
    mi_eval_interval: int = 5


@dataclass
class ExperimentConfig:
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    pga: PGAConfig = field(default_factory=PGAConfig)
    seed: int = 42


# ---------------------------------------------------------------------------
# 2. Channel Frontend (deterministic, for SFB and VJP)
# ---------------------------------------------------------------------------

class DAGFrontend(nn.Module):
    """frontend(X) = tanh(W1 X) + W2 X.

    Full channel: Y = tanh(W1 X) + Z1 + W2 X + Z2 + Z3
                    = frontend(X) + Z_eff
    where Z_eff = Z1 + Z2 + Z3 ~ N(0, sigma_eff^2 I).
    """
    def __init__(self, cfg: ChannelConfig):
        super().__init__()
        self.cfg = cfg
        self.W1 = nn.Parameter(torch.zeros(cfg.m, cfg.d))
        self.W2 = nn.Parameter(torch.zeros(cfg.m, cfg.d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x @ self.W1.T) + x @ self.W2.T

    @property
    def sigma_eff_sq(self) -> float:
        return self.cfg.sigma1**2 + self.cfg.sigma2**2 + self.cfg.sigma3**2


# ---------------------------------------------------------------------------
# 3. SFB MI Evaluation
# ---------------------------------------------------------------------------

def make_sampler_x(cfg: ChannelConfig):
    def sampler_x(B, dev):
        return torch.randn(B, cfg.d, device=dev)
    return sampler_x


class DAGFrontendConst(nn.Module):
    """Buffer-only frontend for SFB MI evaluation (no nn.Parameter)."""
    def __init__(self, W1_data, W2_data):
        super().__init__()
        self.register_buffer('W1', W1_data.detach().clone())
        self.register_buffer('W2', W2_data.detach().clone())

    def forward(self, x):
        return torch.tanh(x @ self.W1.T) + x @ self.W2.T


def evaluate_mi_sfb(frontend, cfg, device):
    """Evaluate I(X; Y) via SFB. sigma_eff^2 = sigma1^2 + sigma2^2 + sigma3^2."""
    t_noise = cfg.sigma1**2 + cfg.sigma2**2 + cfg.sigma3**2
    sampler_x = make_sampler_x(cfg)
    dim_y = cfg.m

    # Buffer-only frozen copy (same pattern as ChannelFrontendConst in precoding)
    frontend_const = DAGFrontendConst(frontend.W1.data, frontend.W2.data).to(device)

    sfb_grid = sfb.LogGridConfig(
        t_min=t_noise, t_max=t_noise * 50, m_points=12, T_lower=t_noise,
    )
    sfb_dsm = sfb.DSMConfig(lr=1e-3, steps=300, batch_size=4096, hidden=128, layers=3)
    sfb_fisher = sfb.FisherConfig(mc_samples=50000)
    sfb_tail = sfb.TailConfig(use_tail=True, cov_trace_est_samples=50000)

    t_vals = sfb.make_log_grid(sfb_grid)
    J_list = []

    for t in t_vals:
        score = sfb.train_dsm_uncond(
            sampler_x=sampler_x, frontend=frontend_const, t=float(t),
            dsm=sfb_dsm, device=device, y_dim=dim_y,
        )
        Jt = sfb.estimate_fisher_from_score(
            score=score, sampler_x=sampler_x, frontend=frontend_const,
            t=float(t), fisher=sfb_fisher, device=device,
        )
        J_list.append(Jt)

    J_hat = np.asarray(J_list, dtype=np.float64)

    tr_cov_fx = sfb.estimate_trace_cov_x(
        sampler_x, device, samples=sfb_tail.cov_trace_est_samples,
        frontend=frontend_const,
    )

    mi = sfb.integrate_mi_log_trapz(
        t_vals, J_hat, dim_y=dim_y,
        T_lower=sfb_grid.T_lower, tail=sfb_tail,
        trace_cov_x=tr_cov_fx,
    )
    return mi


# ---------------------------------------------------------------------------
# 4. Projection
# ---------------------------------------------------------------------------

def project_frobenius(frontend, P):
    """Project onto ||W1||_F^2 + ||W2||_F^2 <= P."""
    with torch.no_grad():
        norm_sq = frontend.W1.norm()**2 + frontend.W2.norm()**2
        if norm_sq > P:
            scale = math.sqrt(P / norm_sq.item())
            frontend.W1.mul_(scale)
            frontend.W2.mul_(scale)


# ---------------------------------------------------------------------------
# 5. PGA Loop (following precoding_prototype/run.py pattern)
# ---------------------------------------------------------------------------

def run_pga(cfg: ExperimentConfig, device: torch.device, finetune: bool = True):
    cc = cfg.channel
    pga = cfg.pga
    t_noise = cc.sigma1**2 + cc.sigma2**2 + cc.sigma3**2
    dim_y = cc.m

    frontend = DAGFrontend(cc).to(device)
    project_frobenius(frontend, pga.P)
    sampler_x = make_sampler_x(cc)

    # Score network (unconditional only — conditional is analytic Gaussian)
    score_model = sfb.ScoreNetMLP(
        dim=dim_y, hidden=pga.score_hidden,
        layers=pga.score_layers, activation="silu",
    ).to(device)
    score_opt = torch.optim.Adam(score_model.parameters(), lr=pga.lr_score)

    mi_vals = []
    mi_iters = []
    norm_W1 = []
    tag = "w/ update" if finetune else "w/o update"

    for k in range(pga.iters):
        # --- MI evaluation (periodically) ---
        if k % pga.mi_eval_interval == 0 or k == pga.iters - 1:
            mi = evaluate_mi_sfb(frontend, cc, device)
            mi_vals.append(mi)
            mi_iters.append(k)
            nw1 = frontend.W1.norm().item()
            norm_W1.append(nw1)
            print(f"[{tag} {k:03d}] MI={mi:.4f}  ||W1||={nw1:.3f}")

        # --- Phase 1: DSM score update ---
        if k == 0 or finetune:
            score_model.train()
            for _ in range(pga.S_inner):
                x = sampler_x(pga.B_dsm, device)
                with torch.no_grad():
                    w_clean = frontend(x)
                loss_dsm = sfb.dsm_loss_uncond(score_model, w_clean, t_noise)
                score_opt.zero_grad()
                loss_dsm.backward()
                nn.utils.clip_grad_norm_(score_model.parameters(), 1.0)
                score_opt.step()
        # else: reuse score from k=0

        # --- Phase 2: VJP gradient step ---
        score_model.eval()
        x = sampler_x(pga.B_grad, device)
        z = torch.randn(pga.B_grad, dim_y, device=device)

        loss_vjp = sfb.vjp_loss(frontend, score_model, x, z, t_noise, stop_grad=True)
        loss_vjp.backward()

        # Gradient ascent (minimize L_vjp = maximize I)
        with torch.no_grad():
            if frontend.W1.grad is not None:
                frontend.W1 -= pga.step_size * frontend.W1.grad
                frontend.W1.grad.zero_()
            if frontend.W2.grad is not None:
                frontend.W2 -= pga.step_size * frontend.W2.grad
                frontend.W2.grad.zero_()
        project_frobenius(frontend, pga.P)

    # Final MI eval
    mi = evaluate_mi_sfb(frontend, cc, device)
    mi_vals.append(mi)
    mi_iters.append(pga.iters)
    norm_W1.append(frontend.W1.norm().item())
    print(f"[{tag} {pga.iters:03d}] MI={mi:.4f}  ||W1||={norm_W1[-1]:.3f}")

    return np.array(mi_vals), np.array(mi_iters), np.array(norm_W1)


# ---------------------------------------------------------------------------
# 6. Plot & Main
# ---------------------------------------------------------------------------

def plot_results(mi_ft, it_ft, mi_no, it_no, fname="fig_nonlinear_multipath_pga.pdf"):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.plot(it_ft, mi_ft, 'o-', label='w/ score update', markersize=5)
    ax.plot(it_no, mi_no, 'x--', label='w/o score update', markersize=6, color='C3')
    ax.set_xlabel("Iteration")
    ax.set_ylabel("I(X; Y)  [nats]")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname)
    print(f"Saved {fname}")


def main():
    cfg = ExperimentConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("\n=== With score updates ===")
    set_seed(cfg.seed)
    mi_ft, it_ft, _ = run_pga(cfg, device, finetune=True)

    print("\n=== Without score updates (ablation) ===")
    set_seed(cfg.seed)
    mi_no, it_no, _ = run_pga(cfg, device, finetune=False)

    plot_results(mi_ft, it_ft, mi_no, it_no)


if __name__ == "__main__":
    main()
