"""Diamond DAG (4 nodes, fully Gaussian): analytical vs Gauss-IG gradient.

Run: uv run python run.py --config config.yaml

Produces:
  results/results.npz
  figures/fig_gradient_comparison.pdf
  figures/fig_error_vs_samples.pdf
"""
import argparse
import datetime
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.diamond import DiamondDAG, build_init
from src.analytical import compute_mi, analytical_gradient, finite_difference_gradient
from src.gauss_ig import gauss_ig_grad


def flatten_blocks(g_tuple):
    return torch.cat([g.reshape(-1) for g in g_tuple]).cpu().numpy().astype(np.float64)


def cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb))


def relerr_l2(a, ref):
    return float(np.linalg.norm(a - ref) / np.linalg.norm(ref))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    cfg_path = here / args.config
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    torch.set_default_dtype(torch.float64)

    d = cfg['channel']['d']
    sigma1 = cfg['channel']['sigma1']
    sigma2 = cfg['channel']['sigma2']
    sigma3 = cfg['channel']['sigma3']
    init_cfg = cfg['channel']['init']
    sample_sizes = list(cfg['sample_sizes'])
    n_seeds = int(cfg['n_seeds'])
    device = torch.device(cfg.get('device', 'cpu'))

    A1, A2, B1, B2 = build_init(
        d=d,
        A1_seed=init_cfg['A1_seed'],
        A2_seed=init_cfg['A2_seed'],
        B1_scale=init_cfg['B1_scale'],
        B2_scale=init_cfg['B2_scale'],
    )
    A1, A2, B1, B2 = A1.to(device), A2.to(device), B1.to(device), B2.to(device)
    sigma1_t = torch.tensor(sigma1, dtype=torch.float64, device=device)
    sigma2_t = torch.tensor(sigma2, dtype=torch.float64, device=device)
    sigma3_t = torch.tensor(sigma3, dtype=torch.float64, device=device)

    print('--- Diamond DAG Gauss-IG sanity experiment ---')
    print(f'd = {d}, sigmas = ({sigma1}, {sigma2}, {sigma3})')
    print(f'sample_sizes = {sample_sizes}')
    print(f'n_seeds      = {n_seeds}')
    print(f'device       = {device}')

    # Analytical ground truth.
    mi_val, gA1, gA2, gB1, gB2 = analytical_gradient(
        A1, A2, B1, B2, sigma1_t, sigma2_t, sigma3_t)
    grad_analytical = flatten_blocks((gA1, gA2, gB1, gB2))
    print(f'I(eta) = {mi_val:.6f} nats; ||grad I||_2 = {np.linalg.norm(grad_analytical):.6f}')

    # Self-test: autograd vs centered finite differences.
    if cfg.get('fd_check', {}).get('enabled', False):
        eps = float(cfg['fd_check']['eps'])
        tol = float(cfg['fd_check']['max_abs_tol'])
        fd = finite_difference_gradient(A1, A2, B1, B2, sigma1_t, sigma2_t, sigma3_t, eps=eps)
        fd_flat = flatten_blocks(fd)
        max_dev = float(np.max(np.abs(grad_analytical - fd_flat)))
        print(f'FD self-test: max-abs deviation = {max_dev:.3e} (tol {tol:.0e})')
        if max_dev > tol:
            raise AssertionError(
                f'analytical gradient disagrees with finite differences: {max_dev:.3e} > {tol:.0e}')

    # Build channel module for Gauss-IG forward+backward.
    channel = DiamondDAG(d, sigma1, sigma2, sigma3, A1, A2, B1, B2).to(device)

    K = len(sample_sizes)
    seeds = list(range(n_seeds))
    P = grad_analytical.size

    grad_gaussig = np.zeros((K, n_seeds, P), dtype=np.float64)
    cosine_sim = np.zeros((K, n_seeds), dtype=np.float64)
    relerr = np.zeros((K, n_seeds), dtype=np.float64)

    print('Running Gauss-IG sweep...')
    for k, N in enumerate(sample_sizes):
        for s_idx, seed in enumerate(seeds):
            gen = torch.Generator(device='cpu')
            gen.manual_seed(int(seed) + 1000 * (k + 1))
            x = torch.randn(N, d, generator=gen, dtype=torch.float64).to(device)
            z1 = torch.randn(N, d, generator=gen, dtype=torch.float64).to(device)
            z2 = torch.randn(N, d, generator=gen, dtype=torch.float64).to(device)
            z3 = torch.randn(N, d, generator=gen, dtype=torch.float64).to(device)
            grads = gauss_ig_grad(channel, x, z1, z2, z3)
            g_flat = flatten_blocks(grads)
            grad_gaussig[k, s_idx] = g_flat
            cosine_sim[k, s_idx] = cosine(g_flat, grad_analytical)
            relerr[k, s_idx] = relerr_l2(g_flat, grad_analytical)
        print(f'  N={N:>6d}: mean cos = {cosine_sim[k].mean():.6f},  '
              f'mean relerr = {relerr[k].mean():.4e}')

    # Persist results.
    results_path = here / cfg['output']['results_path']
    results_path.parent.mkdir(parents=True, exist_ok=True)

    eta_shapes = np.array([(d, d), (d, d), (d, d), (d, d)], dtype=np.int64)
    eta_flat = np.concatenate([
        A1.detach().cpu().numpy().reshape(-1),
        A2.detach().cpu().numpy().reshape(-1),
        B1.detach().cpu().numpy().reshape(-1),
        B2.detach().cpu().numpy().reshape(-1),
    ]).astype(np.float64)

    metadata = {
        'config': cfg,
        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'hostname': platform.node(),
        'platform': platform.platform(),
        'python': sys.version,
        'torch': torch.__version__,
        'numpy': np.__version__,
    }

    np.savez_compressed(
        results_path,
        eta_flat=eta_flat,
        eta_shapes=eta_shapes,
        channel_sigmas=np.array([sigma1, sigma2, sigma3], dtype=np.float64),
        d=np.int64(d),
        mi_analytical=np.float64(mi_val),
        grad_analytical=grad_analytical,
        sample_sizes=np.array(sample_sizes, dtype=np.int64),
        seeds=np.array(seeds, dtype=np.int64),
        grad_gaussig=grad_gaussig,
        cosine_sim=cosine_sim,
        relerr_l2=relerr,
        metadata=json.dumps(metadata),
    )
    print(f'Saved: {results_path}')

    # Figures.
    figures_dir = here / cfg['output']['figures_dir']
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_gradient_comparison(grad_analytical, grad_gaussig, sample_sizes, n_seeds,
                             figures_dir / 'fig_gradient_comparison.pdf')
    plot_error_vs_samples(sample_sizes, cosine_sim, relerr,
                          figures_dir / 'fig_error_vs_samples.pdf')

    # Summary.
    print('\n--- Summary at largest N ---')
    k = K - 1
    cos_mean = cosine_sim[k].mean()
    cos_std = cosine_sim[k].std(ddof=1)
    rel_mean = relerr[k].mean()
    rel_std = relerr[k].std(ddof=1)
    print(f'N = {sample_sizes[k]}')
    print(f'  cosine_sim: mean = {cos_mean:.6f}, std = {cos_std:.3e}')
    print(f'  relerr_l2 : mean = {rel_mean:.4e}, std = {rel_std:.3e}')
    if cos_mean > 0.999 and rel_mean < 0.01:
        print('  PASS: Gauss-IG matches analytical gradient at large N (Cor 1 + Prop S1).')
    else:
        print('  FAIL: thresholds not met. Check estimator / surrogate-loss construction.')


def plot_gradient_comparison(grad_analytical, grad_gaussig, sample_sizes, n_seeds, out_path):
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    k_max = len(sample_sizes) - 1
    g = grad_gaussig[k_max, 0]
    lim = max(np.max(np.abs(grad_analytical)), np.max(np.abs(g))) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color='gray', linestyle='--', linewidth=0.8)
    ax.scatter(grad_analytical, g, s=14, alpha=0.85, color='#1f77b4',
               edgecolor='black', linewidth=0.3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r'analytical $\nabla_\eta I$')
    ax.set_ylabel(r'Gauss-IG estimate')
    ax.set_title(f'$N={sample_sizes[k_max]}$, seed 0', fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'Wrote: {out_path}')


def plot_error_vs_samples(sample_sizes, cosine_sim, relerr, out_path):
    Ns = np.array(sample_sizes, dtype=np.float64)
    rel_mean = relerr.mean(axis=1)
    rel_std = relerr.std(axis=1, ddof=1)
    cos_err_mean = (1.0 - cosine_sim).mean(axis=1)
    cos_err_std = (1.0 - cosine_sim).std(axis=1, ddof=1)

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.errorbar(Ns, rel_mean, yerr=rel_std, marker='o', linestyle='-',
                color='#1f77b4', label=r'$\|\hat g - g_\star\|_2 / \|g_\star\|_2$')
    ax.errorbar(Ns, cos_err_mean, yerr=cos_err_std, marker='s', linestyle='-',
                color='#d62728', label=r'$1-\cos(\hat g, g_\star)$')

    ref = rel_mean[0] * np.sqrt(Ns[0] / Ns)
    ax.plot(Ns, ref, color='gray', linestyle=':', linewidth=0.9,
            label=r'$\propto N^{-1/2}$')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'sample size $N$')
    ax.set_ylabel('error')
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'Wrote: {out_path}')


if __name__ == '__main__':
    main()
