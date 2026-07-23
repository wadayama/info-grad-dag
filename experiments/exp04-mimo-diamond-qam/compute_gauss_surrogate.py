"""Post-hoc analysis: compute Gauss-surrogate MI upper bound at each saved
parameter snapshot, then re-render Fig. 10 with 4 curves (SFB + surrogate
for both linear and clipped passes).

The Gauss-surrogate MI is
    I_Gauss(eta) = 0.5 [ log det Sigma_Y - log det Sigma_eff ],
with Sigma_Y = E[f(X) f(X)^T] + sigma_eff^2 I, evaluated on a single fresh
QAM batch through the deterministic frontend f(X) = H_1 Phi(P_1 X) +
H_2 Phi(P_2 X). It is an upper bound on I(X;Y) because Gaussians maximize
differential entropy under a covariance constraint, and h(Y|X) = h(Z_eff)
holds exactly because Z_eff is Gaussian.

Usage:
    uv run python compute_gauss_surrogate.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.dag_frontend_mimo import MIMODiamondDAG
from src.qam import sample_qam16


def compute_gauss_surrogate_mi(channel, n_eval=8192, generator=None, dtype=torch.float64):
    """Gauss-surrogate MI upper bound at the current channel parameters."""
    const = channel.make_const_copy()
    x = sample_qam16(n_eval, channel.Nt, generator=generator, dtype=dtype)
    with torch.no_grad():
        fx = const(x)
    Sigma_fX = (fx.T @ fx) / n_eval
    m = fx.shape[1]
    sigma_eff_sq = channel.sigma_eff_sq
    Sigma_Y = Sigma_fX + sigma_eff_sq * torch.eye(m, dtype=fx.dtype)
    _, logdet_Y = torch.linalg.slogdet(Sigma_Y)
    return 0.5 * (logdet_Y.item() - m * float(np.log(sigma_eff_sq)))


def build_channel_at_snapshot(P1_re, P1_im, P2_re, P2_im,
                               H1_complex, H2_complex,
                               sigma1, sigma2, sigma3, u_sat):
    """Reconstruct the channel at a saved (seed, iter, pass) parameter snapshot."""
    Nt, _ = P1_re.shape
    Nr = H1_complex.shape[0]
    ch = MIMODiamondDAG(Nt=Nt, Nr=Nr, sigma1=sigma1, sigma2=sigma2, sigma3=sigma3,
                        H1_complex=H1_complex, H2_complex=H2_complex, u_sat=u_sat)
    with torch.no_grad():
        ch.P1_re.copy_(torch.tensor(P1_re, dtype=ch.dtype))
        ch.P1_im.copy_(torch.tensor(P1_im, dtype=ch.dtype))
        ch.P2_re.copy_(torch.tensor(P2_re, dtype=ch.dtype))
        ch.P2_im.copy_(torch.tensor(P2_im, dtype=ch.dtype))
    return ch


def main():
    here = Path(__file__).resolve().parent
    npz_path = here / 'results' / 'results.npz'
    data = np.load(npz_path, allow_pickle=True)

    iterations = data['iterations']
    seeds = data['seeds']
    H1 = data['H1_re'] + 1j * data['H1_im']
    H2 = data['H2_re'] + 1j * data['H2_im']
    u_sat = float(data['u_sat']) if not np.isinf(float(data['u_sat'])) else None

    config = data['metadata']
    import json
    cfg = json.loads(str(config))['config']
    sigma1 = cfg['channel']['sigma1']
    sigma2 = cfg['channel']['sigma2']
    sigma3 = cfg['channel']['sigma3']

    P1_re = data['P1_re']
    P1_im = data['P1_im']
    P2_re = data['P2_re']
    P2_im = data['P2_im']
    P1_re_c = data['P1_re_clipped']
    P1_im_c = data['P1_im_clipped']
    P2_re_c = data['P2_re_clipped']
    P2_im_c = data['P2_im_clipped']

    n_seeds = len(seeds)
    K = len(iterations)
    mi_surrogate_lin = np.zeros((n_seeds, K), dtype=np.float64)
    mi_surrogate_clip = np.zeros((n_seeds, K), dtype=np.float64)

    print('Computing Gauss-surrogate MI at every (seed, iter) snapshot ...')
    print(f'  H1, H2: fixed Rayleigh; sigma_eff^2 = {sigma1**2 + sigma2**2 + sigma3**2:.4f}')
    print(f'  u_sat (clipped pass) = {u_sat}')

    gen = torch.Generator()
    gen.manual_seed(20260510)

    for s in range(n_seeds):
        for k in range(K):
            ch_lin = build_channel_at_snapshot(
                P1_re[s, k], P1_im[s, k], P2_re[s, k], P2_im[s, k],
                H1, H2, sigma1, sigma2, sigma3, u_sat=None)
            mi_surrogate_lin[s, k] = compute_gauss_surrogate_mi(ch_lin, generator=gen)
            ch_clip = build_channel_at_snapshot(
                P1_re_c[s, k], P1_im_c[s, k], P2_re_c[s, k], P2_im_c[s, k],
                H1, H2, sigma1, sigma2, sigma3, u_sat=u_sat)
            mi_surrogate_clip[s, k] = compute_gauss_surrogate_mi(ch_clip, generator=gen)
        print(f'  seed {seeds[s]}: linear surrogate final = {mi_surrogate_lin[s, -1]:.4f}, '
              f'clipped surrogate final = {mi_surrogate_clip[s, -1]:.4f}')

    # Append surrogate arrays to the npz.
    out = dict(data)
    out['mi_gauss_surrogate'] = mi_surrogate_lin
    out['mi_gauss_surrogate_clipped'] = mi_surrogate_clip
    np.savez_compressed(npz_path, **out)
    print(f'\nUpdated: {npz_path}')

    # Render the comparison figure.
    fig_path = here / 'figures' / 'fig_mimo_qam_diamond_pga.pdf'
    plot_pga_with_surrogate(
        iterations,
        mi_sfb_lin=data['mi_gaussig'],
        mi_sfb_clip=data['mi_gaussig_clipped'],
        mi_surr_lin=mi_surrogate_lin,
        mi_surr_clip=mi_surrogate_clip,
        u_sat=u_sat,
        mi_no_precoder=float(data['mi_no_precoder']),
        out_path=fig_path,
    )

    # Summary.
    print('\n--- Final-iter SFB vs Gauss-surrogate ---')
    for label, sfb, surr in [
        ('linear', data['mi_gaussig'][:, -1], mi_surrogate_lin[:, -1]),
        ('clipped', data['mi_gaussig_clipped'][:, -1], mi_surrogate_clip[:, -1]),
    ]:
        sfb_mean, sfb_std = sfb.mean(), sfb.std(ddof=1)
        surr_mean, surr_std = surr.mean(), surr.std(ddof=1)
        gap = surr - sfb
        print(f'  {label}: SFB = {sfb_mean:.4f} +- {sfb_std:.4f},  '
              f'surrogate = {surr_mean:.4f} +- {surr_std:.4f},  '
              f'gap = {gap.mean():.4f} +- {gap.std(ddof=1):.4f} '
              f'(min {gap.min():.4f}, max {gap.max():.4f})')


def plot_pga_with_surrogate(iters, mi_sfb_lin, mi_sfb_clip,
                            mi_surr_lin, mi_surr_clip, u_sat,
                            mi_no_precoder, out_path):
    fig, ax = plt.subplots(figsize=(6, 4))

    # Linear pass: SFB (solid+squares) and surrogate (dashed, no markers)
    m1, s1 = mi_sfb_lin.mean(0), mi_sfb_lin.std(0, ddof=1)
    ax.fill_between(iters, m1 - s1, m1 + s1, color='#2ca02c', alpha=0.18)
    ax.plot(iters, m1, color='#2ca02c', marker='s', markersize=5,
            label='SFB MI, linear')
    m1s = mi_surr_lin.mean(0)
    ax.plot(iters, m1s, color='#2ca02c', linestyle='--',
            label='Gauss-surrogate MI, linear')

    # Clipped pass: SFB (solid+triangles) and surrogate (dashed, no markers)
    m2, s2 = mi_sfb_clip.mean(0), mi_sfb_clip.std(0, ddof=1)
    ax.fill_between(iters, m2 - s2, m2 + s2, color='#ff7f0e', alpha=0.18)
    ax.plot(iters, m2, color='#ff7f0e', marker='^', markersize=6,
            label=fr'SFB MI, clipped ($u_\mathrm{{sat}}={u_sat}$)')
    m2s = mi_surr_clip.mean(0)
    ax.plot(iters, m2s, color='#ff7f0e', linestyle='--',
            label='Gauss-surrogate MI, clipped')

    ax.axhline(mi_no_precoder, color='gray', linestyle=':', linewidth=0.9,
               label=f'no precoder, linear: {mi_no_precoder:.2f} nat')

    ax.set_xlabel('PGA iteration')
    ax.set_ylabel(r'$I(X;Y)$ (nat)')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'Wrote: {out_path}')


if __name__ == '__main__':
    main()
