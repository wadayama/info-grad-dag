#!/usr/bin/env python3
"""
Experiment 2 (Fully Learned Version): 
Projected Gradient Ascent on a constrained multipath Gaussian DAG.

We maximize I(X;Y) for the DAG:
    V1 = eta1 * X + Z1
    V2 = X + Z2
    Y  = eta2 * V1 + V2 + Z3
Subject to eta1^2 + eta2^2 = 1.

Comparison:
  (A) Analytic Gradient (Benchmark)
  (B) Fully Learned Gradient (Proposed)
      - Estimates grad I using Theorem 2.
      - Learns BOTH s_Y(y) and s_{Y|X}(y|x) via DSM at every PGA iteration.
      - No analytic PDF formulas are used for the gradient estimation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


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
# 1. Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ChannelParams:
    sigma_x: float = 1.0
    sigma1: float = 1.0
    sigma2: float = 1.0
    sigma3: float = 1.0


@dataclass
class DSMConfig:
    lr: float = 1e-3
    # Initial training steps (first PGA iteration)
    steps_init: int = 1000      
    # Fine-tuning steps (subsequent iterations, warm-started)
    steps_finetune: int = 200   
    batch_size: int = 4096
    hidden: int = 128
    layers: int = 3
    activation: str = "silu"
    grad_clip: float = 1.0
    weight_decay: float = 0.0
    t_dsm: float = 0.05
    stein_calibrate: bool = True  # Only for s_Y


@dataclass
class MCConfig:
    N_grad: int = 100_000
    batch_size: int = 8192


@dataclass
class PGAConfig:
    eta1_init: float = 1.0
    eta2_init: float = 0.0
    step_size: float = 0.1
    iters: int = 35


@dataclass
class ExperimentConfig:
    channel: ChannelParams = field(default_factory=ChannelParams)
    dsm: DSMConfig = field(default_factory=DSMConfig)
    mc: MCConfig = field(default_factory=MCConfig)
    pga: PGAConfig = field(default_factory=PGAConfig)
    seed: int = 0


# ---------------------------------------------------------------------------
# 2. Multipath DAG model
# ---------------------------------------------------------------------------

class MultipathDAG(nn.Module):
    def __init__(self, eta1: float, eta2: float):
        super().__init__()
        self.eta1 = nn.Parameter(torch.tensor(float(eta1), dtype=torch.float32))
        self.eta2 = nn.Parameter(torch.tensor(float(eta2), dtype=torch.float32))

    def forward(self, x, z1, z2, z3):
        v1 = self.eta1 * x + z1
        v2 = x + z2
        y = self.eta2 * v1 + v2 + z3
        return y


def sample_inputs(B: int, device: torch.device, cp: ChannelParams):
    x = torch.randn(B, 1, device=device) * cp.sigma_x
    z1 = torch.randn(B, 1, device=device) * cp.sigma1
    z2 = torch.randn(B, 1, device=device) * cp.sigma2
    z3 = torch.randn(B, 1, device=device) * cp.sigma3
    return x, z1, z2, z3


def sample_XY(channel: MultipathDAG, cp: ChannelParams, B: int, device: torch.device):
    """Sample (X, Y) pairs for DSM training."""
    with torch.no_grad():
        x, z1, z2, z3 = sample_inputs(B, device, cp)
        y = channel(x, z1, z2, z3)
    return x, y


# ---------------------------------------------------------------------------
# 3. Analytic Formulas (Benchmark & Logging only)
# ---------------------------------------------------------------------------

def multipath_analytic_stats(eta1, eta2, cp):
    G = eta1 * eta2 + 1.0
    sigma_N2 = (eta2 ** 2) * (cp.sigma1 ** 2) + cp.sigma2 ** 2 + cp.sigma3 ** 2
    vY = G ** 2 * (cp.sigma_x ** 2) + sigma_N2
    return G, sigma_N2, vY

def analytic_mi(eta1, eta2, cp):
    _, sigma_N2, vY = multipath_analytic_stats(eta1, eta2, cp)
    return 0.5 * math.log(vY / sigma_N2)

def analytic_grad_eta1(eta1, eta2, cp):
    G, _, vY = multipath_analytic_stats(eta1, eta2, cp)
    return eta2 * G * (cp.sigma_x ** 2) / vY

def analytic_grad_eta2(eta1, eta2, cp):
    G, sigma_N2, vY = multipath_analytic_stats(eta1, eta2, cp)
    sx2, s12 = cp.sigma_x ** 2, cp.sigma1 ** 2
    term1 = (eta1 * G * sx2 + eta2 * s12) / vY
    term2 = eta2 * s12 / sigma_N2
    return term1 - term2


# ---------------------------------------------------------------------------
# 4. Score Networks (Unconditional & Conditional)
# ---------------------------------------------------------------------------

class ScoreNetMLP(nn.Module):
    """Models s(y)"""
    def __init__(self, dim: int = 1, hidden: int = 128, layers: int = 3, activation: str = "silu"):
        super().__init__()
        if activation == "silu": act = nn.SiLU
        elif activation == "relu": act = nn.ReLU
        else: raise ValueError
        mods = []
        in_dim = dim
        for _ in range(layers):
            mods.append(nn.Linear(in_dim, hidden))
            mods.append(act())
            in_dim = hidden
        mods.append(nn.Linear(in_dim, dim))
        self.net = nn.Sequential(*mods)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.net(y)


class ConditionalScoreNetMLP(nn.Module):
    """Models s(y|x). Input is [y, x]."""
    def __init__(self, dim_y: int = 1, dim_x: int = 1, hidden: int = 128, layers: int = 3, activation: str = "silu"):
        super().__init__()
        if activation == "silu": act = nn.SiLU
        elif activation == "relu": act = nn.ReLU
        else: raise ValueError
        mods = []
        in_dim = dim_y + dim_x
        for _ in range(layers):
            mods.append(nn.Linear(in_dim, hidden))
            mods.append(act())
            in_dim = hidden
        mods.append(nn.Linear(in_dim, dim_y))
        self.net = nn.Sequential(*mods)

    def forward(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([y, x], dim=1)
        return self.net(inp)


# ---------------------------------------------------------------------------
# 5. DSM Loss & Dual Training
# ---------------------------------------------------------------------------

def dsm_loss_uncond(score_model: nn.Module, w: torch.Tensor, t: float) -> torch.Tensor:
    """DSM for s(y)"""
    eps = torch.randn_like(w)
    y = w + math.sqrt(t) * eps
    target = -eps / math.sqrt(t)
    pred = score_model(y)
    return F.mse_loss(pred, target)

def dsm_loss_cond(score_model: nn.Module, y_clean: torch.Tensor, x: torch.Tensor, t: float) -> torch.Tensor:
    """DSM for s(y|x)"""
    eps = torch.randn_like(y_clean)
    y_noisy = y_clean + math.sqrt(t) * eps
    target = -eps / math.sqrt(t)
    pred = score_model(y_noisy, x)
    return F.mse_loss(pred, target)


def train_dual_scores(
    channel: MultipathDAG, 
    cp: ChannelParams, 
    dsm_cfg: DSMConfig, 
    device: torch.device,
    init_s_y: Optional[ScoreNetMLP],
    init_s_ygx: Optional[ConditionalScoreNetMLP],
    num_steps: int
) -> Tuple[ScoreNetMLP, ConditionalScoreNetMLP]:
    """
    Train (or fine-tune) both s(y) and s(y|x) for the current channel.
    Warm-start is used if init models are provided.
    """
    # Initialize s(y)
    if init_s_y is None:
        s_y = ScoreNetMLP(hidden=dsm_cfg.hidden, layers=dsm_cfg.layers, activation=dsm_cfg.activation).to(device)
    else:
        s_y = init_s_y.to(device)
    
    # Initialize s(y|x)
    if init_s_ygx is None:
        s_ygx = ConditionalScoreNetMLP(hidden=dsm_cfg.hidden, layers=dsm_cfg.layers, activation=dsm_cfg.activation).to(device)
    else:
        s_ygx = init_s_ygx.to(device)

    s_y.train()
    s_ygx.train()

    opt_y = torch.optim.AdamW(s_y.parameters(), lr=dsm_cfg.lr, weight_decay=dsm_cfg.weight_decay)
    opt_ygx = torch.optim.AdamW(s_ygx.parameters(), lr=dsm_cfg.lr, weight_decay=dsm_cfg.weight_decay)
    t = dsm_cfg.t_dsm

    for _ in range(num_steps):
        # Sample data (X, Y) from CURRENT channel parameters
        x, y = sample_XY(channel, cp, dsm_cfg.batch_size, device)

        # Update s(y)
        loss_y = dsm_loss_uncond(s_y, y, t)
        opt_y.zero_grad(set_to_none=True)
        loss_y.backward()
        if dsm_cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(s_y.parameters(), dsm_cfg.grad_clip)
        opt_y.step()

        # Update s(y|x)
        loss_ygx = dsm_loss_cond(s_ygx, y, x, t)
        opt_ygx.zero_grad(set_to_none=True)
        loss_ygx.backward()
        if dsm_cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(s_ygx.parameters(), dsm_cfg.grad_clip)
        opt_ygx.step()

    return s_y, s_ygx


@torch.no_grad()
def stein_calibrate_uncond(
    score_model: nn.Module, channel: MultipathDAG, cp: ChannelParams, device: torch.device
) -> float:
    """Calibrate unconditional score only."""
    _, y = sample_XY(channel, cp, 8192, device)
    s = score_model(y)
    den = (y * s).sum(dim=1).mean().item()
    if abs(den) < 1e-12: return 1.0
    return float(-1.0 / den)


@torch.no_grad()
def stein_calibrate_cond(
    score_model_cond: nn.Module, channel: MultipathDAG, cp: ChannelParams, device: torch.device,
    n_x: int = 200, n_y_per_x: int = 50
) -> float:
    """
    Stein calibration for conditional score s(y|x).

    For each fixed x, we use: E_{Y|X=x}[ <Y - E[Y|X=x], s(Y|X=x)> ] = -1
    We estimate E[Y|X=x] empirically and then calibrate.
    """
    calibration_vals = []

    for _ in range(n_x):
        # Sample one x
        x_single = torch.randn(1, 1, device=device) * cp.sigma_x
        x_rep = x_single.expand(n_y_per_x, 1)

        # Sample multiple y's for this x
        z1 = torch.randn(n_y_per_x, 1, device=device) * cp.sigma1
        z2 = torch.randn(n_y_per_x, 1, device=device) * cp.sigma2
        z3 = torch.randn(n_y_per_x, 1, device=device) * cp.sigma3
        y = channel(x_rep, z1, z2, z3)

        # Estimate E[Y|X=x]
        y_mean = y.mean(dim=0, keepdim=True)
        y_centered = y - y_mean

        # Compute <Y - E[Y|X], s(Y|X)>
        s_cond = score_model_cond(y, x_rep)
        inner = (y_centered * s_cond).sum(dim=1).mean().item()
        calibration_vals.append(inner)

    den = float(np.mean(calibration_vals))
    if abs(den) < 1e-12:
        return 1.0
    return float(-1.0 / den)


# ---------------------------------------------------------------------------
# 6. Gradient Estimator (Fully Learned)
# ---------------------------------------------------------------------------

def make_score_vec_fully_learned(
    score_model_uncond: nn.Module,
    score_model_cond: nn.Module,
    stein_c_uncond: float = 1.0,
    stein_c_cond: float = 1.0
):
    """
    Purely learned score vector: vec(x,y) = c_cond * s_hat(y|x) - c_uncond * s_hat(y)
    """
    def score_vec(x, y):
        sY_given_X = score_model_cond(y, x)
        sY = score_model_uncond(y)
        return (stein_c_cond * sY_given_X) - (stein_c_uncond * sY)
    return score_vec


def estimate_grad_vjp(
    channel: MultipathDAG, cp: ChannelParams, mc_cfg: MCConfig, device: torch.device,
    score_vec_fn: Callable
) -> Tuple[float, float]:
    """Estimate grad I via Theorem 2."""
    channel.zero_grad()
    N = mc_cfg.N_grad
    done = 0
    while done < N:
        B = min(mc_cfg.batch_size, N - done)
        x, z1, z2, z3 = sample_inputs(B, device, cp)
        y = channel(x, z1, z2, z3)
        vec = score_vec_fn(x, y).detach()
        loss = (y * vec).sum() / float(N)
        loss.backward()
        done += B
    return channel.eta1.grad.item(), channel.eta2.grad.item()


# ---------------------------------------------------------------------------
# 7. Projected Gradient Ascent (PGA) Routines
# ---------------------------------------------------------------------------

def run_pga_analytic(cfg: ExperimentConfig):
    cp = cfg.channel
    pga = cfg.pga
    
    # Init on unit circle
    eta1, eta2 = pga.eta1_init, pga.eta2_init
    r = math.hypot(eta1, eta2)
    if r > 0: eta1, eta2 = eta1/r, eta2/r

    mi_vals, eta1_vals, eta2_vals = [], [], []

    for t in range(pga.iters + 1):
        mi_vals.append(analytic_mi(eta1, eta2, cp))
        eta1_vals.append(eta1)
        eta2_vals.append(eta2)

        if t == pga.iters: break

        g1 = analytic_grad_eta1(eta1, eta2, cp)
        g2 = analytic_grad_eta2(eta1, eta2, cp)
        
        eta1 += pga.step_size * g1
        eta2 += pga.step_size * g2
        
        # Project
        r = math.hypot(eta1, eta2)
        if r > 0: eta1, eta2 = eta1/r, eta2/r

    return np.array(mi_vals), np.array(eta1_vals), np.array(eta2_vals)


def run_pga_fully_learned(cfg: ExperimentConfig, device: torch.device, finetune: bool = True):
    """Run PGA with fully learned scores.

    Args:
        finetune: If True, warm-start fine-tune scores at each iteration.
                  If False, train scores only at t=0 and reuse them (no drift correction).
    """
    cp, dsm_cfg, mc_cfg, pga = cfg.channel, cfg.dsm, cfg.mc, cfg.pga

    channel = MultipathDAG(pga.eta1_init, pga.eta2_init).to(device)
    with torch.no_grad():
        v = torch.stack([channel.eta1, channel.eta2])
        v = v / (torch.linalg.norm(v) + 1e-9)
        channel.eta1.copy_(v[0])
        channel.eta2.copy_(v[1])

    mi_vals, eta1_vals, eta2_vals = [], [], []

    # Keep models to warm-start
    s_y: Optional[ScoreNetMLP] = None
    s_ygx: Optional[ConditionalScoreNetMLP] = None

    for t in range(pga.iters + 1):
        eta1_curr = channel.eta1.item()
        eta2_curr = channel.eta2.item()

        # Log TRUE MI for fair comparison (we optimize blindly, but evaluate truth)
        mi_vals.append(analytic_mi(eta1_curr, eta2_curr, cp))
        eta1_vals.append(eta1_curr)
        eta2_vals.append(eta2_curr)

        tag = "finetune" if finetune else "no-finetune"
        print(f"[{tag} Iter {t:02d}] MI={mi_vals[-1]:.4f} (eta1={eta1_curr:.2f}, eta2={eta2_curr:.2f})")

        if t == pga.iters: break

        # 1. Train Dual Scores
        if t == 0:
            # Always train from scratch at first iteration
            s_y, s_ygx = train_dual_scores(
                channel, cp, dsm_cfg, device,
                init_s_y=None, init_s_ygx=None, num_steps=dsm_cfg.steps_init
            )
        elif finetune:
            # Warm-start fine-tuning (drift correction)
            s_y, s_ygx = train_dual_scores(
                channel, cp, dsm_cfg, device,
                init_s_y=s_y, init_s_ygx=s_ygx, num_steps=dsm_cfg.steps_finetune
            )
        # else: reuse s_y, s_ygx from t=0 (no drift correction)

        s_y.eval()
        s_ygx.eval()

        # 2. Calibrate Both Scores
        stein_c_uncond = 1.0
        stein_c_cond = 1.0
        if dsm_cfg.stein_calibrate:
            stein_c_uncond = stein_calibrate_uncond(s_y, channel, cp, device)
            stein_c_cond = stein_calibrate_cond(s_ygx, channel, cp, device)

        # 3. Estimate Gradient
        score_vec = make_score_vec_fully_learned(s_y, s_ygx, stein_c_uncond, stein_c_cond)
        g1, g2 = estimate_grad_vjp(channel, cp, mc_cfg, device, score_vec)

        # 4. Update & Project
        with torch.no_grad():
            channel.eta1 += pga.step_size * g1
            channel.eta2 += pga.step_size * g2

            v = torch.stack([channel.eta1, channel.eta2])
            n = torch.linalg.norm(v)
            if n > 0:
                v = v / n
                channel.eta1.copy_(v[0])
                channel.eta2.copy_(v[1])

        channel.zero_grad()

    return np.array(mi_vals), np.array(eta1_vals), np.array(eta2_vals)


# ---------------------------------------------------------------------------
# 8. Plotting & Main
# ---------------------------------------------------------------------------

def compute_optimal_mi(cp: ChannelParams):
    from scipy.optimize import minimize_scalar
    def neg_mi(theta):
        return -analytic_mi(math.cos(theta), math.sin(theta), cp)
    res = minimize_scalar(neg_mi, bounds=(0, 2*np.pi), method='bounded')
    return -res.fun

def compute_optimal_eta(cp: ChannelParams):
    from scipy.optimize import minimize_scalar
    def neg_mi(theta):
        return -analytic_mi(math.cos(theta), math.sin(theta), cp)
    # Search in first quadrant (positive eta1, eta2)
    res = minimize_scalar(neg_mi, bounds=(0, np.pi/2), method='bounded')
    return math.cos(res.x), math.sin(res.x)


def plot_results(mi_ana, eta1_ana, eta2_ana,
                  mi_learn, eta1_learn, eta2_learn,
                  mi_opt, eta1_opt, eta2_opt,
                  mi_noft=None, eta1_noft=None, eta2_noft=None,
                  fname="fig_multipath_dag_pga_fully_learned.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Left: MI vs iteration
    ax = axes[0]
    ax.axhline(y=mi_opt, color='r', ls='--', label='Optimal')
    ax.plot(mi_ana, label='PGA (Analytic Grad)', lw=2)
    ax.plot(mi_learn, 'o-', label='PGA (Learned, w/ score update)', markersize=4)
    if mi_noft is not None:
        ax.plot(mi_noft, 'x--', label='PGA (Learned, w/o score update)', markersize=5, color='C3')
    ax.set_xlabel("Iteration")
    ax.set_ylabel("I(X;Y)")
    ax.legend(fontsize=8)
    ax.grid(True)

    # Right: eta trajectory
    ax = axes[1]
    ax.axhline(y=eta1_opt, color='r', ls='--', alpha=0.7, label=r'Optimal $\eta_1$')
    ax.axhline(y=eta2_opt, color='b', ls='--', alpha=0.7, label=r'Optimal $\eta_2$')
    ax.plot(eta1_ana, 'C0-', label=r'$\eta_1$ (Analytic)', lw=2)
    ax.plot(eta2_ana, 'C1-', label=r'$\eta_2$ (Analytic)', lw=2)
    ax.plot(eta1_learn, 'C0o-', label=r'$\eta_1$ (Learned)', markersize=4)
    ax.plot(eta2_learn, 'C1s-', label=r'$\eta_2$ (Learned)', markersize=4)
    if eta1_noft is not None:
        ax.plot(eta1_noft, 'C0x--', label=r'$\eta_1$ (w/o update)', markersize=5)
        ax.plot(eta2_noft, 'C1x--', label=r'$\eta_2$ (w/o update)', markersize=5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"$\eta$")
    ax.set_ylim([0, 1])
    ax.legend(loc='best', fontsize=7)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(fname)
    print(f"Saved {fname}")

def main():
    cfg = ExperimentConfig()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    mi_opt = compute_optimal_mi(cfg.channel)
    eta1_opt, eta2_opt = compute_optimal_eta(cfg.channel)
    print(f"Optimal MI: {mi_opt:.4f}, eta1={eta1_opt:.4f}, eta2={eta2_opt:.4f}")

    print("\nRunning Analytic PGA...")
    mi_ana, eta1_ana, eta2_ana = run_pga_analytic(cfg)

    print("\nRunning Fully Learned PGA (with warm-start)...")
    set_seed(cfg.seed)
    mi_learn, eta1_learn, eta2_learn = run_pga_fully_learned(cfg, device, finetune=True)

    print("\nRunning Fully Learned PGA (no fine-tuning, ablation)...")
    set_seed(cfg.seed)
    mi_noft, eta1_noft, eta2_noft = run_pga_fully_learned(cfg, device, finetune=False)

    plot_results(mi_ana, eta1_ana, eta2_ana,
                 mi_learn, eta1_learn, eta2_learn,
                 mi_opt, eta1_opt, eta2_opt,
                 mi_noft, eta1_noft, eta2_noft)

if __name__ == "__main__":
    main()