"""Compute the clipped no-precoder baseline MI for the MIMO diamond DAG.

The baseline precoder is P_i = c I with c = sqrt(P_total / (2 Nt)) saturating
the joint Frobenius constraint, applied through the same TX-side soft tanh
clipper Phi as the clipped pass. This complements the existing linear
no-precoder baseline (u_sat=None) so that the clipped trajectory of
fig_mimo_qam_diamond_pga has its own apples-to-apples reference point.

Reads channel realization H1, H2 from results/results.npz so the channel
matches the optimization runs.

Run: uv run python compute_clipped_baseline.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.dag_frontend_mimo import MIMODiamondDAG
from src.gaussig_pga import make_qam_sampler
from src.mi_eval import evaluate_mi_sfb


def main():
    here = Path(__file__).resolve().parent
    data = np.load(here / 'results' / 'results.npz', allow_pickle=True)
    cfg = json.loads(str(data['metadata']))['config']

    Nt = cfg['channel']['Nt']
    Nr = cfg['channel']['Nr']
    sigma1 = cfg['channel']['sigma1']
    sigma2 = cfg['channel']['sigma2']
    sigma3 = cfg['channel']['sigma3']
    P_total = float(cfg['constraint']['power_budget'])
    u_sat = float(data['u_sat'])
    if not math.isfinite(u_sat):
        raise SystemExit('u_sat in results is not finite; clipped baseline n/a.')

    H1 = data['H1_re'] + 1j * data['H1_im']
    H2 = data['H2_re'] + 1j * data['H2_im']

    torch.set_default_dtype(torch.float64)
    device = torch.device('cpu')

    qam_sampler = make_qam_sampler(Nt)
    def mi_evaluator(channel):
        return evaluate_mi_sfb(channel, qam_sampler, device)

    # P_i = c I (real), saturating the joint Frobenius budget.
    c = math.sqrt(P_total / (2.0 * Nt))
    print(f'  c = sqrt(P/(2 Nt)) = {c:.6f}, u_sat = {u_sat}')

    # ---- Linear no-precoder (sanity: must match results.npz mi_no_precoder) ----
    ch_lin = MIMODiamondDAG(Nt=Nt, Nr=Nr, sigma1=sigma1, sigma2=sigma2, sigma3=sigma3,
                            H1_complex=H1, H2_complex=H2, u_sat=None).to(device)
    with torch.no_grad():
        I_ = torch.eye(Nt, dtype=torch.float64) * c
        ch_lin.P1_re.copy_(I_); ch_lin.P1_im.zero_()
        ch_lin.P2_re.copy_(I_); ch_lin.P2_im.zero_()
    mi_lin = mi_evaluator(ch_lin)
    print(f'  Linear no-precoder MI (sanity): {mi_lin:.4f} nat (saved: {float(data["mi_no_precoder"]):.4f})')

    # ---- Clipped no-precoder ----
    ch_clip = MIMODiamondDAG(Nt=Nt, Nr=Nr, sigma1=sigma1, sigma2=sigma2, sigma3=sigma3,
                             H1_complex=H1, H2_complex=H2, u_sat=u_sat).to(device)
    with torch.no_grad():
        ch_clip.P1_re.copy_(I_); ch_clip.P1_im.zero_()
        ch_clip.P2_re.copy_(I_); ch_clip.P2_im.zero_()
    mi_clip = mi_evaluator(ch_clip)
    print(f'  Clipped no-precoder MI         : {mi_clip:.4f} nat')
    print(f'  Loss from clipping (no-precoder): {mi_lin - mi_clip:+.4f} nat')

    # Quick saturation check: how much of the precoder output saturates?
    gen = torch.Generator(); gen.manual_seed(20260513)
    from src.qam import sample_qam16
    x = sample_qam16(8192, Nt, generator=gen, dtype=torch.float64).to(device)
    with torch.no_grad():
        u = x @ (ch_clip._P_tilde(ch_clip.P1_re, ch_clip.P1_im)).T
        sat_frac = float((u.abs() > u_sat).float().mean())
    print(f'  Saturation fraction at no-precoder (|u|>{u_sat}): {sat_frac*100:.1f}%')

    # Save.
    out = dict(data)
    out['mi_no_precoder_clipped'] = np.float64(mi_clip)
    np.savez_compressed(here / 'results' / 'results.npz', **out)
    print('  -> appended mi_no_precoder_clipped to results.npz')


if __name__ == '__main__':
    main()
