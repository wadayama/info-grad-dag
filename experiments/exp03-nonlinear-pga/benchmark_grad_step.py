"""Benchmark: per-iteration gradient-step wallclock for DSM-IG vs Gauss-IG.

Measures the cost of the gradient computation only (no MI evaluation, no
projection). The full PGA loop wallclock reported in run.py also includes
the SFB MI evaluation, which dominates and is identical between the two
estimators.

DSM-IG per-iter gradient step:
  - S_inner=5 DSM updates of the score model on the current channel state
  - 1 VJP backward through the channel for the gradient estimate
Gauss-IG per-iter gradient step:
  - 1 forward sample
  - closed-form moment estimation (Sigma, A, Sigma_c)
  - 1 VJP backward through the channel for the gradient estimate

Run: uv run python benchmark_grad_step.py
"""
import math
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sfblib as sfb
from src.dag_frontend import DAGFrontend, make_sampler_x
from src.gauss_ig import gauss_ig_grad_generic


def setup_channel(seed=0):
    torch.manual_seed(seed)
    channel = DAGFrontend(d=8, m=8, sigma1=0.3, sigma2=0.3, sigma3=0.3)
    with torch.no_grad():
        for p in channel.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return channel


def benchmark_dsmig(num_warmup=2, num_iters=50,
                    S_inner=5, B_dsm=4096, lr_score=1e-3,
                    score_hidden=128, score_layers=3, B_grad=128):
    device = 'cpu'
    channel = setup_channel(seed=0)
    sampler_x = make_sampler_x(channel.d)
    t_noise = channel.sigma_eff_sq

    score_model = sfb.ScoreNetMLP(
        dim=channel.m, hidden=score_hidden, layers=score_layers, activation='silu',
    ).to(device)
    score_opt = torch.optim.Adam(score_model.parameters(), lr=lr_score)

    print('  [DSM-IG] warmstarting score model (1000 DSM steps) ...')
    for _ in range(1000):
        x = sampler_x(B_dsm, device)
        with torch.no_grad():
            w_clean = channel(x)
        loss_dsm = sfb.dsm_loss_uncond(score_model, w_clean, t_noise)
        score_opt.zero_grad()
        loss_dsm.backward()
        nn.utils.clip_grad_norm_(score_model.parameters(), 1.0)
        score_opt.step()

    def one_step():
        score_model.train()
        for _ in range(S_inner):
            x = sampler_x(B_dsm, device)
            with torch.no_grad():
                w_clean = channel(x)
            loss_dsm = sfb.dsm_loss_uncond(score_model, w_clean, t_noise)
            score_opt.zero_grad()
            loss_dsm.backward()
            nn.utils.clip_grad_norm_(score_model.parameters(), 1.0)
            score_opt.step()
        score_model.eval()
        x = sampler_x(B_grad, device)
        z = torch.randn(B_grad, channel.m, device=device)
        loss_vjp = sfb.vjp_loss(channel, score_model, x, z, t_noise, stop_grad=True)
        for p in channel.parameters():
            if p.grad is not None:
                p.grad.zero_()
        loss_vjp.backward()

    for _ in range(num_warmup):
        one_step()

    times = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        one_step()
        times.append(time.perf_counter() - t0)
    return times


def benchmark_gaussig(num_warmup=2, num_iters=50, n_samples=128):
    device = 'cpu'
    channel = setup_channel(seed=0)

    def sampler(channel, n_samples, generator, device):
        sigma_eff = math.sqrt(channel.sigma_eff_sq)
        x = torch.randn(n_samples, channel.d, generator=generator, device=device)
        z = torch.randn(n_samples, channel.m, generator=generator, device=device)
        y = channel(x) + sigma_eff * z
        return x, y

    for _ in range(num_warmup):
        gauss_ig_grad_generic(channel, sampler, n_samples, device=device)

    times = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        gauss_ig_grad_generic(channel, sampler, n_samples, device=device)
        times.append(time.perf_counter() - t0)
    return times


def main():
    print('--- Per-iteration gradient-step wallclock benchmark ---')
    print('  Channel: d=m=8, sigma_eff^2 = 0.27 (3 * 0.3^2), CPU torch.float32')
    print('  DSM-IG: S_inner=5, B_dsm=4096, B_grad=128, score MLP 3x128 SiLU, AdamW lr=1e-3')
    print('  Gauss-IG: N_samples=128, closed-form moments, no NN')
    print()

    t_d = benchmark_dsmig(num_warmup=2, num_iters=50)
    t_g = benchmark_gaussig(num_warmup=2, num_iters=50)

    mu_d_ms = statistics.mean(t_d) * 1e3
    sd_d_ms = statistics.stdev(t_d) * 1e3
    mu_g_ms = statistics.mean(t_g) * 1e3
    sd_g_ms = statistics.stdev(t_g) * 1e3
    ratio = mu_d_ms / mu_g_ms

    print()
    print('--- Results (50 timed iterations after 2 warmup) ---')
    print(f'  DSM-IG  per-iter grad step: {mu_d_ms:6.2f} +- {sd_d_ms:5.2f} ms')
    print(f'  Gauss-IG per-iter grad step: {mu_g_ms:6.2f} +- {sd_g_ms:5.2f} ms')
    print(f'  Ratio  DSM-IG / Gauss-IG  : {ratio:6.1f}x')


if __name__ == '__main__':
    main()
