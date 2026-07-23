"""Scalar diamond DAG (d=1): b1 sweep + Gauss-IG sanity check.

Run: uv run python run.py --config config.yaml

Produces:
  results/results.npz
  figures/fig_scalar_diamond_sweep.pdf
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
from src.diamond import DiamondDAG
from src.analytical import compute_mi, analytical_gradient, finite_difference_gradient
from src.gauss_ig import gauss_ig_grad


def make_scalar_channel(a1, a2, b1, b2, sigma1, sigma2, sigma3, dtype=torch.float64):
    A1 = torch.tensor([[a1]], dtype=dtype)
    A2 = torch.tensor([[a2]], dtype=dtype)
    B1 = torch.tensor([[b1]], dtype=dtype)
    B2 = torch.tensor([[b2]], dtype=dtype)
    return DiamondDAG(d=1, sigma1=sigma1, sigma2=sigma2, sigma3=sigma3,
                      A1_init=A1, A2_init=A2, B1_init=B1, B2_init=B2,
                      dtype=dtype)


def analytical_at(a1, a2, b1, b2, sigma1, sigma2, sigma3):
    """Returns (I, gA1, gA2, gB1, gB2) — all scalars."""
    A1 = torch.tensor([[a1]], dtype=torch.float64)
    A2 = torch.tensor([[a2]], dtype=torch.float64)
    B1 = torch.tensor([[b1]], dtype=torch.float64)
    B2 = torch.tensor([[b2]], dtype=torch.float64)
    s1 = torch.tensor(sigma1, dtype=torch.float64)
    s2 = torch.tensor(sigma2, dtype=torch.float64)
    s3 = torch.tensor(sigma3, dtype=torch.float64)
    mi, gA1, gA2, gB1, gB2 = analytical_gradient(A1, A2, B1, B2, s1, s2, s3)
    return mi, gA1.item(), gA2.item(), gB1.item(), gB2.item()


def quad_interp_argmax(x, y):
    """Quadratic interpolation around the discrete argmax of y(x)."""
    k = int(np.argmax(y))
    if k == 0 or k == len(x) - 1:
        return float(x[k])
    x0, x1, x2 = x[k - 1], x[k], x[k + 1]
    y0, y1, y2 = y[k - 1], y[k], y[k + 1]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0) + x0 ** 2 * (y1 - y2)) / denom
    if a >= 0:
        return float(x[k])
    return float(-b / (2 * a))


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def relerr_l2(a, ref):
    return float(np.linalg.norm(a - ref) / np.linalg.norm(ref))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    with open(here / args.config) as f:
        cfg = yaml.safe_load(f)

    torch.set_default_dtype(torch.float64)

    a1 = cfg['channel']['a1']
    a2 = cfg['channel']['a2']
    b2 = cfg['channel']['b2_fixed']
    sigma1 = cfg['channel']['sigma1']
    sigma2 = cfg['channel']['sigma2']
    sigma3 = cfg['channel']['sigma3']

    sweep = cfg['sweep']
    theta_grid = np.linspace(sweep['grid_min'], sweep['grid_max'], sweep['grid_n'])
    sweep_sample_sizes = list(sweep['sample_sizes'])
    n_seeds = int(cfg['n_seeds'])
    seeds = list(range(n_seeds))

    device = torch.device(cfg.get('device', 'cpu'))

    print('--- exp02 scalar diamond Gauss-IG sanity ---')
    print(f'(a1, a2, b2) = ({a1}, {a2}, {b2})')
    print(f'sigmas = ({sigma1}, {sigma2}, {sigma3})')
    print(f'b1 grid: {sweep["grid_min"]:.2f} -> {sweep["grid_max"]:.2f}, {sweep["grid_n"]} points')
    print(f'sweep N = {sweep_sample_sizes}, seeds = {n_seeds}')

    # Analytical sweep curves.
    K = sweep['grid_n']
    I_curve = np.zeros(K, dtype=np.float64)
    gA1_curve = np.zeros(K, dtype=np.float64)
    gA2_curve = np.zeros(K, dtype=np.float64)
    gB1_curve = np.zeros(K, dtype=np.float64)
    gB2_curve = np.zeros(K, dtype=np.float64)
    for k, b1 in enumerate(theta_grid):
        mi, ga1, ga2, gb1, gb2 = analytical_at(a1, a2, b1, b2, sigma1, sigma2, sigma3)
        I_curve[k] = mi
        gA1_curve[k] = ga1
        gA2_curve[k] = ga2
        gB1_curve[k] = gb1
        gB2_curve[k] = gb2
    grad_curve_analytical = gB1_curve

    b1_star = quad_interp_argmax(theta_grid, I_curve)
    print(f'analytical I(b1) peak (grid argmax = {theta_grid[int(np.argmax(I_curve))]:.4f}, '
          f'quad-refined b1* = {b1_star:.4f}, peak I = {I_curve.max():.4f} nat)')

    # FD self-test at b1_star (or grid mid).
    fd_idx = int(np.argmin(np.abs(theta_grid - b1_star)))
    b1_fd = theta_grid[fd_idx]
    if cfg.get('fd_check', {}).get('enabled', False):
        eps = float(cfg['fd_check']['eps'])
        tol = float(cfg['fd_check']['max_abs_tol'])
        A1 = torch.tensor([[a1]], dtype=torch.float64)
        A2 = torch.tensor([[a2]], dtype=torch.float64)
        B1 = torch.tensor([[b1_fd]], dtype=torch.float64)
        B2 = torch.tensor([[b2]], dtype=torch.float64)
        s1 = torch.tensor(sigma1, dtype=torch.float64)
        s2 = torch.tensor(sigma2, dtype=torch.float64)
        s3 = torch.tensor(sigma3, dtype=torch.float64)
        mi_a, gA1_a, gA2_a, gB1_a, gB2_a = analytical_gradient(A1, A2, B1, B2, s1, s2, s3)
        fd = finite_difference_gradient(A1, A2, B1, B2, s1, s2, s3, eps=eps)
        ad_flat = np.array([gA1_a.item(), gA2_a.item(), gB1_a.item(), gB2_a.item()])
        fd_flat = np.array([f.flatten()[0].item() for f in fd])
        max_dev = float(np.max(np.abs(ad_flat - fd_flat)))
        print(f'FD self-test at b1={b1_fd:.4f}: max-abs deviation = {max_dev:.3e} (tol {tol:.0e})')
        if max_dev > tol:
            raise AssertionError(f'autograd vs FD disagree: {max_dev:.3e} > {tol:.0e}')

    # Sweep loop: Gauss-IG estimate of dI/db1 across (b1, N, seed).
    Ksw = len(sweep_sample_sizes)
    grad_curve_gaussig = np.zeros((Ksw, n_seeds, K), dtype=np.float64)

    print('Running b1 sweep...')
    for k_b, b1 in enumerate(theta_grid):
        channel = make_scalar_channel(a1, a2, b1, b2, sigma1, sigma2, sigma3).to(device)
        for k_n, N in enumerate(sweep_sample_sizes):
            for s_idx, seed in enumerate(seeds):
                gen = torch.Generator(device='cpu')
                gen.manual_seed(seed + 1000 * k_n + 1_000_000 * k_b)
                x = torch.randn(N, 1, generator=gen, dtype=torch.float64).to(device)
                z1 = torch.randn(N, 1, generator=gen, dtype=torch.float64).to(device)
                z2 = torch.randn(N, 1, generator=gen, dtype=torch.float64).to(device)
                z3 = torch.randn(N, 1, generator=gen, dtype=torch.float64).to(device)
                gA1, gA2, gB1, gB2 = gauss_ig_grad(channel, x, z1, z2, z3)
                grad_curve_gaussig[k_n, s_idx, k_b] = gB1.item()
    print('  sweep done.')

    # Error-vs-N at off-optimum operating point.
    err_cfg = cfg['error_vs_N']
    b1_err = err_cfg['operating_point_frac'] * b1_star
    err_sample_sizes = list(err_cfg['sample_sizes'])
    Ke = len(err_sample_sizes)
    print(f'error-vs-N at b1 = {b1_err:.4f} ({err_cfg["operating_point_frac"]} * b1_star)')

    _, ga1_e, ga2_e, gb1_e, gb2_e = analytical_at(a1, a2, b1_err, b2, sigma1, sigma2, sigma3)
    errN_grad_analytical = np.array([ga1_e, ga2_e, gb1_e, gb2_e], dtype=np.float64)

    errN_grad_gaussig = np.zeros((Ke, n_seeds, 4), dtype=np.float64)
    errN_cosine = np.zeros((Ke, n_seeds), dtype=np.float64)
    errN_relerr = np.zeros((Ke, n_seeds), dtype=np.float64)

    channel_err = make_scalar_channel(a1, a2, b1_err, b2, sigma1, sigma2, sigma3).to(device)
    for k_n, N in enumerate(err_sample_sizes):
        for s_idx, seed in enumerate(seeds):
            gen = torch.Generator(device='cpu')
            gen.manual_seed(seed + 7919 * (k_n + 1))
            x = torch.randn(N, 1, generator=gen, dtype=torch.float64).to(device)
            z1 = torch.randn(N, 1, generator=gen, dtype=torch.float64).to(device)
            z2 = torch.randn(N, 1, generator=gen, dtype=torch.float64).to(device)
            z3 = torch.randn(N, 1, generator=gen, dtype=torch.float64).to(device)
            gA1, gA2, gB1, gB2 = gauss_ig_grad(channel_err, x, z1, z2, z3)
            g_flat = np.array([gA1.item(), gA2.item(), gB1.item(), gB2.item()])
            errN_grad_gaussig[k_n, s_idx] = g_flat
            errN_cosine[k_n, s_idx] = cosine(g_flat, errN_grad_analytical)
            errN_relerr[k_n, s_idx] = relerr_l2(g_flat, errN_grad_analytical)
        print(f'  N={N:>6d}: mean cos = {errN_cosine[k_n].mean():.6f},  '
              f'mean relerr = {errN_relerr[k_n].mean():.4e}')

    # Persist.
    results_path = here / cfg['output']['results_path']
    results_path.parent.mkdir(parents=True, exist_ok=True)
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
        theta_grid=theta_grid,
        I_curve=I_curve,
        grad_curve_analytical=grad_curve_analytical,
        grad_curve_gA1=gA1_curve,
        grad_curve_gA2=gA2_curve,
        grad_curve_gB2=gB2_curve,
        grad_curve_gaussig=grad_curve_gaussig,
        sweep_sample_sizes=np.array(sweep_sample_sizes, dtype=np.int64),
        seeds=np.array(seeds, dtype=np.int64),
        b1_star=np.float64(b1_star),
        b1_err=np.float64(b1_err),
        errN_sample_sizes=np.array(err_sample_sizes, dtype=np.int64),
        errN_grad_analytical=errN_grad_analytical,
        errN_grad_gaussig=errN_grad_gaussig,
        errN_cosine=errN_cosine,
        errN_relerr_l2=errN_relerr,
        metadata=json.dumps(metadata),
    )
    print(f'Saved: {results_path}')

    # Figures.
    figures_dir = here / cfg['output']['figures_dir']
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_sweep(theta_grid, I_curve, grad_curve_analytical, grad_curve_gaussig,
               sweep_sample_sizes, b1_star,
               figures_dir / 'fig_scalar_diamond_sweep.pdf')
    plot_error_vs_samples(err_sample_sizes, errN_cosine, errN_relerr,
                          figures_dir / 'fig_error_vs_samples.pdf')

    # Summary.
    print('\n--- Summary at largest sweep N ---')
    k_max = Ksw - 1
    g_mean = grad_curve_gaussig[k_max].mean(axis=0)
    g_std = grad_curve_gaussig[k_max].std(axis=0, ddof=1)
    relerr = np.linalg.norm(g_mean - grad_curve_analytical) / np.linalg.norm(grad_curve_analytical)
    max_relerr_per_point = np.max(np.abs(g_mean - grad_curve_analytical) /
                                  (np.abs(grad_curve_analytical) + 1e-12))
    print(f'N = {sweep_sample_sizes[k_max]}: '
          f'curve relerr_l2 = {relerr:.4e}, max |dev|/|grad| per point = {max_relerr_per_point:.4e}')
    print(f'mean per-point sigma = {g_std.mean():.4e}')


def plot_sweep(theta, I_curve, grad_an, grad_gi, Ns, b1_star, out_path):
    # Style matched to fig_nonlinear_multipath_pga.pdf (Fig. 6): figsize=(6, ...),
    # default linewidth, markersize=5/6, legend fontsize=10.
    fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True,
                             gridspec_kw={'height_ratios': [1, 1.4]})

    ax1 = axes[0]
    ax1.plot(theta, I_curve, color='black')
    ax1.axvline(b1_star, color='gray', linestyle='--', linewidth=0.8)
    ax1.set_ylabel(r'$I(\eta)$ (nat)')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('(a)', loc='left')

    ax2 = axes[1]
    ax2.axhline(0.0, color='gray', linestyle=':', linewidth=0.7)
    ax2.axvline(b1_star, color='gray', linestyle='--', linewidth=0.8)
    ax2.plot(theta, grad_an, color='black', label='analytical')
    k = 0
    N = Ns[k]
    mean = grad_gi[k].mean(axis=0)
    std = grad_gi[k].std(axis=0, ddof=1)
    ax2.fill_between(theta, mean - std, mean + std, color='#d62728', alpha=0.2)
    ax2.plot(theta, mean, color='#d62728', linewidth=0.0, marker='^', markersize=6,
             label=f'Gauss-IG ($N={N}$)')
    ax2.set_xlabel(r'$b_1$')
    ax2.set_ylabel(r'$\partial I / \partial b_1$')
    ax2.legend(fontsize=10, loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_title('(b)', loc='left')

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
