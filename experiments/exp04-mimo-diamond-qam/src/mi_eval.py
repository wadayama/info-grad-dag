"""Score-to-Fisher bridge MI evaluation, channel-agnostic refactor.

The channel must expose:
  - `sigma_eff_sq` (per-real-dim total noise variance after collapsing the DAG),
  - `d`, `m` (real-stacked input/output dims),
  - `make_const_copy()` returning a buffer-only frozen frontend.

The caller passes a `sampler_x(B, dev) -> Tensor (B, d)` matching the input
distribution (Gaussian, QAM, ...).
"""

import numpy as np
import torch

import sfblib as sfb


def evaluate_mi_sfb(channel, sampler_x, device,
                    grid_m_points=12, fisher_mc_samples=50000,
                    dsm_steps=300, dsm_batch=4096):
    t_noise = channel.sigma_eff_sq
    dim_y = channel.m

    frontend_const = channel.make_const_copy().to(device)

    sfb_grid = sfb.LogGridConfig(
        t_min=t_noise, t_max=t_noise * 50, m_points=grid_m_points, T_lower=t_noise,
    )
    sfb_dsm = sfb.DSMConfig(lr=1e-3, steps=dsm_steps, batch_size=dsm_batch, hidden=128, layers=3)
    sfb_fisher = sfb.FisherConfig(mc_samples=fisher_mc_samples)
    sfb_tail = sfb.TailConfig(use_tail=True, cov_trace_est_samples=fisher_mc_samples)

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
    return float(mi)
