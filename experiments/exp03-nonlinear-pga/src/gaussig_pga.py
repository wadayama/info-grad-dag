"""Gauss-IG branch of PGA. Same interface as pga_dsmig."""
import math

import torch

from src.dag_frontend import project_frobenius_
from src.gauss_ig import gauss_ig_grad_generic
from src.mi_eval import evaluate_mi_sfb


def _channel_sampler(channel, n_samples, generator, device):
    """Draw (x, y = channel(x) + sigma_eff * z) with autograd flowing through y."""
    sigma_eff = math.sqrt(channel.sigma_eff_sq)
    x = torch.randn(n_samples, channel.d, generator=generator, device=device)
    z = torch.randn(n_samples, channel.m, generator=generator, device=device)
    y = channel(x) + sigma_eff * z
    return x, y


def pga_gaussig(channel, device, *,
                num_iters=50, step_size=0.05, P=10.0, n_samples=128,
                mi_eval_interval=1, generator=None):
    """Run PGA with Gauss-IG gradient. Returns mi[0..num_iters], W1_traj, W2_traj."""
    project_frobenius_(channel, P)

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
    print(f'  [Gauss-IG iter   0] MI={mi0:.4f}')

    for k in range(num_iters):
        grads = gauss_ig_grad_generic(channel, _channel_sampler, n_samples,
                                      generator=generator, device=device)
        params = list(channel.parameters())
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.add_(g, alpha=step_size)
        project_frobenius_(channel, P)

        if (k + 1) % mi_eval_interval == 0 or (k + 1) == num_iters:
            mi = _record()
            print(f'  [Gauss-IG iter {k + 1:3d}] MI={mi:.4f}  '
                  f'||W1||_F={channel.W1.norm().item():.3f}  '
                  f'||W2||_F={channel.W2.norm().item():.3f}')

    return mi_traj, W1_traj, W2_traj
