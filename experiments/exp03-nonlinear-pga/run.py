"""DSM-IG vs Gauss-IG PGA on the 8-dim nonlinear multipath DAG.

Run: uv run python run.py --config config.yaml

Produces:
  results/results.npz
  figures/fig_nonlinear_pga_comparison.pdf
"""
import argparse
import datetime
import json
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
from src.dag_frontend import DAGFrontend
from src.dsmig_pga import pga_dsmig
from src.gaussig_pga import pga_gaussig


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_channel(cfg, device):
    cc = cfg['channel']
    return DAGFrontend(d=cc['d'], m=cc['m'],
                       sigma1=cc['sigma1'], sigma2=cc['sigma2'], sigma3=cc['sigma3']).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    with open(here / args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg.get('device', 'cpu'))
    n_seeds = int(cfg['n_seeds'])
    seeds = list(range(n_seeds))
    num_iters = int(cfg['pga']['num_iters'])
    mi_eval_interval = int(cfg['pga']['mi_eval_interval'])

    # Iterations at which MI is recorded: {0, k, 2k, ..., num_iters}.
    rec_iters = [0] + [j for j in range(mi_eval_interval, num_iters + 1, mi_eval_interval)]
    if rec_iters[-1] != num_iters:
        rec_iters.append(num_iters)
    rec_iters = sorted(set(rec_iters))
    K = len(rec_iters)

    print('--- exp03: DSM-IG vs Gauss-IG PGA on nonlinear multipath DAG ---')
    print(f'channel: d={cfg["channel"]["d"]}, m={cfg["channel"]["m"]}, '
          f'sigmas=({cfg["channel"]["sigma1"]}, {cfg["channel"]["sigma2"]}, {cfg["channel"]["sigma3"]})')
    print(f'PGA: {num_iters} iters, step={cfg["pga"]["step_size"]}, P={cfg["constraint"]["power_budget"]}')
    print(f'seeds: {seeds}; recording MI at iters {rec_iters}')
    print(f'device: {device}')

    mi_dsmig = np.full((n_seeds, K), np.nan, dtype=np.float64)
    mi_gaussig = np.full((n_seeds, K), np.nan, dtype=np.float64)
    W1_dsmig = np.zeros((n_seeds, K, cfg['channel']['m'], cfg['channel']['d']), dtype=np.float64)
    W2_dsmig = np.zeros_like(W1_dsmig)
    W1_gaussig = np.zeros_like(W1_dsmig)
    W2_gaussig = np.zeros_like(W1_dsmig)
    wallclock_dsmig = np.zeros(n_seeds, dtype=np.float64)
    wallclock_gaussig = np.zeros(n_seeds, dtype=np.float64)

    for s_idx, seed in enumerate(seeds):
        print(f'\n=== seed {seed} ===')
        # DSM-IG branch
        set_global_seed(seed)
        channel = build_channel(cfg, device)
        t0 = time.time()
        mi_traj, W1_traj, W2_traj = pga_dsmig(
            channel, device,
            num_iters=num_iters,
            step_size=cfg['pga']['step_size'],
            P=cfg['constraint']['power_budget'],
            S_inner=cfg['dsmig']['dsm_steps_per_iter'],
            B_dsm=cfg['dsmig']['dsm_batch'],
            lr_score=float(cfg['dsmig']['lr_score']),
            score_hidden=cfg['dsmig']['score_hidden'],
            score_layers=cfg['dsmig']['score_layers'],
            B_grad=cfg['dsmig']['batch_size'],
            mi_eval_interval=mi_eval_interval,
        )
        wallclock_dsmig[s_idx] = time.time() - t0
        assert len(mi_traj) == K, f'DSM-IG: got {len(mi_traj)} recordings, expected {K}'
        mi_dsmig[s_idx] = mi_traj
        for k in range(K):
            W1_dsmig[s_idx, k] = W1_traj[k].numpy()
            W2_dsmig[s_idx, k] = W2_traj[k].numpy()

        # Gauss-IG branch (independent run, same seed)
        set_global_seed(seed)
        channel = build_channel(cfg, device)
        gen = torch.Generator(device='cpu')
        gen.manual_seed(seed)
        t0 = time.time()
        mi_traj, W1_traj, W2_traj = pga_gaussig(
            channel, device,
            num_iters=num_iters,
            step_size=cfg['pga']['step_size'],
            P=cfg['constraint']['power_budget'],
            n_samples=cfg['gaussig']['n_samples'],
            mi_eval_interval=mi_eval_interval,
            generator=gen,
        )
        wallclock_gaussig[s_idx] = time.time() - t0
        assert len(mi_traj) == K, f'Gauss-IG: got {len(mi_traj)} recordings, expected {K}'
        mi_gaussig[s_idx] = mi_traj
        for k in range(K):
            W1_gaussig[s_idx, k] = W1_traj[k].numpy()
            W2_gaussig[s_idx, k] = W2_traj[k].numpy()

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
        mi_dsmig=mi_dsmig,
        mi_gaussig=mi_gaussig,
        W1_dsmig=W1_dsmig,
        W2_dsmig=W2_dsmig,
        W1_gaussig=W1_gaussig,
        W2_gaussig=W2_gaussig,
        wallclock_dsmig=wallclock_dsmig,
        wallclock_gaussig=wallclock_gaussig,
        metadata=json.dumps(metadata),
    )
    print(f'\nSaved: {results_path}')

    # Figure.
    figures_dir = here / cfg['output']['figures_dir']
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_comparison(np.array(rec_iters), mi_dsmig, mi_gaussig,
                    figures_dir / 'fig_nonlinear_pga_comparison.pdf')

    # Summary.
    print('\n--- Summary at final iter ---')
    print(f'  DSM-IG:   MI = {mi_dsmig[:, -1].mean():.4f} +- {mi_dsmig[:, -1].std(ddof=1):.4f} '
          f'(wallclock {wallclock_dsmig.mean():.1f}s/seed)')
    print(f'  Gauss-IG: MI = {mi_gaussig[:, -1].mean():.4f} +- {mi_gaussig[:, -1].std(ddof=1):.4f} '
          f'(wallclock {wallclock_gaussig.mean():.1f}s/seed)')


def plot_comparison(iters, mi_dsmig, mi_gaussig, out_path):
    # Style matched to fig_nonlinear_multipath_pga.pdf (Fig. 6).
    fig, ax = plt.subplots(figsize=(6, 4))

    for arr, color, marker, label in [
        (mi_dsmig, '#1f77b4', 'o', 'DSM-IG (w/ score update)'),
        (mi_gaussig, '#2ca02c', 's', 'Gauss-IG'),
    ]:
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1)
        ax.fill_between(iters, mean - std, mean + std, color=color, alpha=0.18)
        ax.plot(iters, mean, color=color, marker=marker, markersize=5, label=label)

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
