"""DSM-IG branch of PGA, ported from
2025-DAG/experiments/nonlinear_multipath/nonlinear_multipath_pga.py:run_pga (lines 199-270).

Behavior identical to the 'finetune=True' (= w/ score update) path:
- DSM warmstart at iter 0, S_inner=5 DSM steps per subsequent iteration.
- VJP gradient with batch B_grad=128.
- Stein calibration is handled by sfb.vjp_loss internally where applicable.

Returns the FULL per-iteration MI trajectory (mi_eval_interval=1 here so the curve is
directly comparable to Gauss-IG which evaluates MI every iter).
"""

import torch
import torch.nn as nn

import sfblib as sfb

from src.dag_frontend import project_frobenius_, make_sampler_x
from src.mi_eval import evaluate_mi_sfb


def pga_dsmig(channel, device, *,
              num_iters=50, step_size=0.05, P=10.0,
              S_inner=5, B_dsm=4096, lr_score=1e-3,
              score_hidden=128, score_layers=3,
              B_grad=128, mi_eval_interval=1):
    """Run PGA with DSM-IG gradient. Returns mi[0..num_iters], W1_traj, W2_traj.

    iter k records the state AFTER k gradient steps. mi[0] is the initial-state MI.
    """
    project_frobenius_(channel, P)
    sampler_x = make_sampler_x(channel.d)
    t_noise = channel.sigma_eff_sq

    score_model = sfb.ScoreNetMLP(
        dim=channel.m, hidden=score_hidden, layers=score_layers, activation='silu',
    ).to(device)
    score_opt = torch.optim.Adam(score_model.parameters(), lr=lr_score)

    mi_traj = []
    W1_traj = []
    W2_traj = []

    def _record():
        mi = evaluate_mi_sfb(channel, device)
        mi_traj.append(mi)
        W1_traj.append(channel.W1.detach().cpu().clone())
        W2_traj.append(channel.W2.detach().cpu().clone())
        return mi

    mi0 = _record()
    print(f'  [DSM-IG iter   0] MI={mi0:.4f}')

    for k in range(num_iters):
        # Phase 1: DSM update (warmstart at k=0 done jointly with the per-iter steps).
        score_model.train()
        steps = S_inner if k > 0 else max(S_inner, 1000)  # warmstart 1000 steps at iter 0
        for _ in range(steps):
            x = sampler_x(B_dsm, device)
            with torch.no_grad():
                w_clean = channel(x)
            loss_dsm = sfb.dsm_loss_uncond(score_model, w_clean, t_noise)
            score_opt.zero_grad()
            loss_dsm.backward()
            nn.utils.clip_grad_norm_(score_model.parameters(), 1.0)
            score_opt.step()

        # Phase 2: VJP gradient.
        score_model.eval()
        x = sampler_x(B_grad, device)
        z = torch.randn(B_grad, channel.m, device=device)

        loss_vjp = sfb.vjp_loss(channel, score_model, x, z, t_noise, stop_grad=True)
        loss_vjp.backward()

        with torch.no_grad():
            if channel.W1.grad is not None:
                channel.W1 -= step_size * channel.W1.grad
                channel.W1.grad.zero_()
            if channel.W2.grad is not None:
                channel.W2 -= step_size * channel.W2.grad
                channel.W2.grad.zero_()
        project_frobenius_(channel, P)

        if (k + 1) % mi_eval_interval == 0 or (k + 1) == num_iters:
            mi = _record()
            print(f'  [DSM-IG iter {k + 1:3d}] MI={mi:.4f}  '
                  f'||W1||_F={channel.W1.norm().item():.3f}  '
                  f'||W2||_F={channel.W2.norm().item():.3f}')

    return mi_traj, W1_traj, W2_traj
