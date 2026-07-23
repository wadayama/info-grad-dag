"""Gauss-IG PGA on a complex MIMO multipath diamond with 16-QAM input.

Run: uv run python run.py --config config.yaml

Produces:
  results/results.npz
  figures/fig_mimo_qam_diamond_pga.pdf
"""
import argparse
import datetime
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.dag_frontend_mimo import MIMODiamondDAG, generate_rayleigh_channel
from src.gaussig_pga import pga_gaussig_qam, make_qam_sampler
from src.mi_eval import evaluate_mi_sfb


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_channel(cfg, H1, H2, u_sat=None):
    cc = cfg['channel']
    return MIMODiamondDAG(
        Nt=cc['Nt'], Nr=cc['Nr'],
        sigma1=cc['sigma1'], sigma2=cc['sigma2'], sigma3=cc['sigma3'],
        H1_complex=H1, H2_complex=H2, u_sat=u_sat,
    )


def run_pass(cfg, H1, H2, u_sat, seeds, K, rec_iters, mi_evaluator, device, label):
    """Run a single pass (linear or clipped) over all seeds. Returns mi (S,K) and parameter snapshots."""
    Nt = cfg['channel']['Nt']
    P_total = float(cfg['constraint']['power_budget'])
    n_seeds = len(seeds)
    mi = np.full((n_seeds, K), np.nan, dtype=np.float64)
    P1_re_all = np.zeros((n_seeds, K, Nt, Nt), dtype=np.float64)
    P1_im_all = np.zeros_like(P1_re_all)
    P2_re_all = np.zeros_like(P1_re_all)
    P2_im_all = np.zeros_like(P1_re_all)
    wallclock = np.zeros(n_seeds, dtype=np.float64)

    for s_idx, seed in enumerate(seeds):
        print(f'\n=== {label} seed {seed} ===')
        set_global_seed(seed)
        channel = build_channel(cfg, H1, H2, u_sat=u_sat).to(device)
        with torch.no_grad():
            for p in channel.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        gen = torch.Generator(device='cpu')
        gen.manual_seed(seed)
        t0 = time.time()
        mi_traj, (P1r, P1i, P2r, P2i) = pga_gaussig_qam(
            channel, device, mi_evaluator,
            num_iters=int(cfg['pga']['num_iters']),
            step_size=cfg['pga']['step_size'],
            P=P_total, n_samples=cfg['gaussig']['n_samples'],
            mi_eval_interval=int(cfg['pga']['mi_eval_interval']), generator=gen,
        )
        wallclock[s_idx] = time.time() - t0
        assert len(mi_traj) == K, f'got {len(mi_traj)} mi recordings, expected {K}'
        mi[s_idx] = mi_traj
        for k in range(K):
            P1_re_all[s_idx, k] = P1r[k].numpy()
            P1_im_all[s_idx, k] = P1i[k].numpy()
            P2_re_all[s_idx, k] = P2r[k].numpy()
            P2_im_all[s_idx, k] = P2i[k].numpy()
    return mi, P1_re_all, P1_im_all, P2_re_all, P2_im_all, wallclock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    with open(here / args.config) as f:
        cfg = yaml.safe_load(f)

    torch.set_default_dtype(torch.float64)

    Nt = cfg['channel']['Nt']
    Nr = cfg['channel']['Nr']
    n_seeds = int(cfg['n_seeds'])
    seeds = list(range(n_seeds))
    num_iters = int(cfg['pga']['num_iters'])
    mi_eval_interval = int(cfg['pga']['mi_eval_interval'])
    P_total = float(cfg['constraint']['power_budget'])
    device = torch.device(cfg.get('device', 'cpu'))

    rec_iters = [0] + [j for j in range(mi_eval_interval, num_iters + 1, mi_eval_interval)]
    if rec_iters[-1] != num_iters:
        rec_iters.append(num_iters)
    rec_iters = sorted(set(rec_iters))
    K = len(rec_iters)

    # Fixed Rayleigh channel realizations (one per experiment).
    H1 = generate_rayleigh_channel(Nr, Nt, seed=cfg['channel']['channel_seed'])
    H2 = generate_rayleigh_channel(Nr, Nt, seed=cfg['channel']['channel_seed'] + 1)

    qam_sampler_for_sfb = make_qam_sampler(Nt)
    def mi_evaluator(channel):
        return evaluate_mi_sfb(channel, qam_sampler_for_sfb, device)

    print('--- exp04: Gauss-IG PGA on MIMO diamond (4x4 complex, 16-QAM) ---')
    print(f'sigma_eff^2 = {cfg["channel"]["sigma1"]**2 + cfg["channel"]["sigma2"]**2 + cfg["channel"]["sigma3"]**2:.4f}')
    print(f'P_total = {P_total}, PGA: {num_iters} iters, step = {cfg["pga"]["step_size"]}')
    print(f'recording MI at iters {rec_iters}')
    print(f'seeds = {seeds}, n_samples = {cfg["gaussig"]["n_samples"]}')

    # No-precoder baseline (linear): P_i = c I s.t. ||P1||_F^2 + ||P2||_F^2 = P_total.
    print('\nComputing no-precoder baselines ...')
    c = math.sqrt(P_total / (2.0 * Nt))
    baseline_channel = build_channel(cfg, H1, H2, u_sat=None).to(device)
    with torch.no_grad():
        I_ = torch.eye(Nt, dtype=torch.float64) * c
        baseline_channel.P1_re.copy_(I_)
        baseline_channel.P1_im.zero_()
        baseline_channel.P2_re.copy_(I_)
        baseline_channel.P2_im.zero_()
    mi_no_precoder = mi_evaluator(baseline_channel)
    print(f'  Linear:  MI(P_i = c I) = {mi_no_precoder:.4f} nat (c = {c:.4f})')

    mi_qam_ceiling = Nt * math.log(16.0)  # nat
    print(f'  16-QAM ceiling: Nt * log(16) = {mi_qam_ceiling:.4f} nat')

    u_sat = cfg.get('clipper', {}).get('u_sat', None)

    # Pass 1: linear (u_sat = None).
    print('\n--- Pass 1: linear (no clipper) ---')
    mi_lin, P1re_lin, P1im_lin, P2re_lin, P2im_lin, wc_lin = run_pass(
        cfg, H1, H2, u_sat=None, seeds=seeds, K=K, rec_iters=rec_iters,
        mi_evaluator=mi_evaluator, device=device, label='linear')

    # Pass 2: clipped (u_sat = cfg value).
    if u_sat is not None and math.isfinite(u_sat):
        print(f'\n--- Pass 2: clipped (u_sat = {u_sat}) ---')
        mi_clip, P1re_clip, P1im_clip, P2re_clip, P2im_clip, wc_clip = run_pass(
            cfg, H1, H2, u_sat=u_sat, seeds=seeds, K=K, rec_iters=rec_iters,
            mi_evaluator=mi_evaluator, device=device, label='clipped')
    else:
        mi_clip = np.full_like(mi_lin, np.nan)
        P1re_clip = np.zeros_like(P1re_lin); P1im_clip = np.zeros_like(P1im_lin)
        P2re_clip = np.zeros_like(P2re_lin); P2im_clip = np.zeros_like(P2im_lin)
        wc_clip = np.zeros_like(wc_lin)
        u_sat = float('inf')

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
        seeds=np.array(seeds, dtype=np.int64),
        iterations=np.array(rec_iters, dtype=np.int64),
        u_sat=np.float64(u_sat),
        mi_gaussig=mi_lin,                          # backwards-compatible name
        mi_gaussig_clipped=mi_clip,
        mi_no_precoder=np.float64(mi_no_precoder),
        mi_qam_ceiling=np.float64(mi_qam_ceiling),
        P1_re=P1re_lin, P1_im=P1im_lin,
        P2_re=P2re_lin, P2_im=P2im_lin,
        P1_re_clipped=P1re_clip, P1_im_clipped=P1im_clip,
        P2_re_clipped=P2re_clip, P2_im_clipped=P2im_clip,
        H1_re=H1.real, H1_im=H1.imag,
        H2_re=H2.real, H2_im=H2.imag,
        wallclock_per_seed=wc_lin,
        wallclock_per_seed_clipped=wc_clip,
        metadata=json.dumps(metadata),
    )
    print(f'\nSaved: {results_path}')

    figures_dir = here / cfg['output']['figures_dir']
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_pga(np.array(rec_iters), mi_lin, mi_clip, u_sat,
             mi_no_precoder, mi_qam_ceiling,
             figures_dir / 'fig_mimo_qam_diamond_pga.pdf')

    print('\n--- Summary ---')
    print(f'  Linear  Gauss-IG final MI: {mi_lin[:, -1].mean():.4f} +- {mi_lin[:, -1].std(ddof=1):.4f} nat')
    if not np.isnan(mi_clip).all():
        print(f'  Clipped Gauss-IG final MI: {mi_clip[:, -1].mean():.4f} +- {mi_clip[:, -1].std(ddof=1):.4f} nat (u_sat = {u_sat})')
    print(f'  No-precoder MI (linear):   {mi_no_precoder:.4f} nat')
    print(f'  16-QAM ceiling:            {mi_qam_ceiling:.4f} nat')
    print(f'  wallclock/seed (linear):   {wc_lin.mean():.1f} s')
    if not np.isnan(mi_clip).all():
        print(f'  wallclock/seed (clipped):  {wc_clip.mean():.1f} s')


def plot_pga(iters, mi_gaussig, mi_gaussig_clipped, u_sat,
             mi_no_precoder, mi_qam_ceiling, out_path):
    # Style matched to fig_nonlinear_multipath_pga.pdf (Fig. 6).
    fig, ax = plt.subplots(figsize=(6, 4))

    # Linear pass.
    mean = mi_gaussig.mean(axis=0)
    std = mi_gaussig.std(axis=0, ddof=1)
    ax.fill_between(iters, mean - std, mean + std, color='#2ca02c', alpha=0.18)
    ax.plot(iters, mean, color='#2ca02c', marker='s', markersize=5,
            label='Gauss-IG, linear')

    # Clipped pass (if available).
    if not np.isnan(mi_gaussig_clipped).all():
        mean_c = mi_gaussig_clipped.mean(axis=0)
        std_c = mi_gaussig_clipped.std(axis=0, ddof=1)
        ax.fill_between(iters, mean_c - std_c, mean_c + std_c, color='#ff7f0e', alpha=0.18)
        ax.plot(iters, mean_c, color='#ff7f0e', marker='^', markersize=6,
                label=fr'Gauss-IG, clipped ($u_\mathrm{{sat}}={u_sat}$)')

    ax.axhline(mi_no_precoder, color='gray', linestyle='--', linewidth=0.9,
               label=f'no precoder, linear: {mi_no_precoder:.2f} nat')

    ax.set_xlabel('PGA iteration')
    ax.set_ylabel(r'$I(X;Y)$ (nat)')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'Wrote: {out_path}')


if __name__ == '__main__':
    main()
