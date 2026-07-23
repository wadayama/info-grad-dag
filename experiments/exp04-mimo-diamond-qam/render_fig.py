"""Re-render fig_mimo_qam_diamond_pga.pdf from already-computed results.npz.

Reads SFB-MI trajectories, post-hoc Gauss-surrogate trajectories, and the two
no-precoder baselines (linear and clipped) and produces the manuscript figure.

Idempotent: does not recompute anything; only re-plots.

Run: uv run python render_fig.py
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def main():
    here = Path(__file__).resolve().parent
    d = np.load(here / 'results' / 'results.npz', allow_pickle=True)

    iters = d['iterations']
    u_sat = float(d['u_sat'])
    mi_sfb_lin = d['mi_gaussig']
    mi_sfb_clip = d['mi_gaussig_clipped']
    mi_surr_lin = d['mi_gauss_surrogate']
    mi_surr_clip = d['mi_gauss_surrogate_clipped']
    mi_np_lin = float(d['mi_no_precoder'])
    if 'mi_no_precoder_clipped' not in d.files:
        raise SystemExit('mi_no_precoder_clipped not in npz; run compute_clipped_baseline.py first.')
    mi_np_clip = float(d['mi_no_precoder_clipped'])

    fig, ax = plt.subplots(figsize=(6, 4))

    # Linear pass: SFB solid + squares; Gauss-surrogate dashed.
    m1, s1 = mi_sfb_lin.mean(0), mi_sfb_lin.std(0, ddof=1)
    ax.fill_between(iters, m1 - s1, m1 + s1, color='#2ca02c', alpha=0.18)
    ax.plot(iters, m1, color='#2ca02c', marker='s', markersize=5,
            label='SFB MI, linear')
    ax.plot(iters, mi_surr_lin.mean(0), color='#2ca02c', linestyle='--',
            label='Gauss-surrogate MI, linear')

    # Clipped pass: SFB solid + triangles; Gauss-surrogate dashed.
    m2, s2 = mi_sfb_clip.mean(0), mi_sfb_clip.std(0, ddof=1)
    ax.fill_between(iters, m2 - s2, m2 + s2, color='#ff7f0e', alpha=0.18)
    ax.plot(iters, m2, color='#ff7f0e', marker='^', markersize=6,
            label=fr'SFB MI, clipped ($u_\mathrm{{sat}}={u_sat}$)')
    ax.plot(iters, mi_surr_clip.mean(0), color='#ff7f0e', linestyle='--',
            label='Gauss-surrogate MI, clipped')

    # Two baselines: linear no-precoder (matches linear trajectory) and clipped
    # no-precoder (matches clipped trajectory).
    ax.axhline(mi_np_lin, color='gray', linestyle=':', linewidth=0.9,
               label=f'no precoder, linear: {mi_np_lin:.2f} nat')
    ax.axhline(mi_np_clip, color='dimgray', linestyle=':', linewidth=0.9,
               label=f'no precoder, clipped: {mi_np_clip:.2f} nat')

    ax.set_xlabel('PGA iteration')
    ax.set_ylabel(r'$I(X;Y)$ (nat)')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = here / 'figures' / 'fig_mimo_qam_diamond_pga.pdf'
    fig.savefig(out_path)
    plt.close(fig)
    print(f'Wrote: {out_path}')
    print(f'  linear no-precoder MI : {mi_np_lin:.4f} nat')
    print(f'  clipped no-precoder MI: {mi_np_clip:.4f} nat')


if __name__ == '__main__':
    main()
