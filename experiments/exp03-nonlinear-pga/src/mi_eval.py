"""Score-to-Fisher bridge MI evaluation, ported from
2025-DAG/experiments/nonlinear_multipath/nonlinear_multipath_pga.py:evaluate_mi_sfb (lines 136-178).

Uses sfblib (https://github.com/wadayama/sfblib).
"""
from pathlib import Path

import numpy as np
import torch

import sfblib as sfb

from src.dag_frontend import DAGFrontendConst, make_sampler_x


def evaluate_mi_sfb(channel, device,
                    grid_m_points=12, fisher_mc_samples=50000,
                    dsm_steps=300, dsm_batch=4096):
    """I(X; Y) for Y = channel(X) + N(0, sigma_eff^2 I_m), via SFB."""
    t_noise = channel.sigma_eff_sq
    sampler_x = make_sampler_x(channel.d)
    dim_y = channel.m

    frontend_const = DAGFrontendConst(channel.W1.data, channel.W2.data).to(device)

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
