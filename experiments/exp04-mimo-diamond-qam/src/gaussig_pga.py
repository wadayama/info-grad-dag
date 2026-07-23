"""Gauss-IG PGA loop for the MIMO diamond DAG with QAM input."""
import torch

from src.gauss_ig import gauss_ig_grad_generic
from src.projection import project_frobenius_
from src.qam import sample_qam16


def make_qam_sampler(Nt, dtype=torch.float64):
    """sampler_x(B, dev) -> (B, 2*Nt) real-stacked QAM-16 samples."""
    def sampler_x(B, dev, generator=None):
        if generator is None:
            return sample_qam16(B, Nt, generator=None, dtype=dtype).to(dev)
        return sample_qam16(B, Nt, generator=generator, dtype=dtype).to(dev)
    # SFB expects the (B, dev) signature without generator; we provide both.
    def sampler_for_sfb(B, dev):
        return sampler_x(B, dev, generator=None)
    sampler_for_sfb.with_generator = sampler_x
    return sampler_for_sfb


def _qam_channel_sampler_factory(Nt, dtype=torch.float64):
    """Factory for the (channel, n_samples, generator, device) sampler used by
    gauss_ig_grad_generic. Returns (x, y) with autograd flowing from y to
    channel.parameters()."""
    def sampler(channel, n_samples, generator, device):
        x = sample_qam16(n_samples, Nt, generator=generator, dtype=dtype).to(device)
        y = channel(x)
        return x, y
    return sampler


def pga_gaussig_qam(channel, device, mi_evaluator, *,
                   num_iters=50, step_size=0.05, P=10.0, n_samples=128,
                   mi_eval_interval=1, generator=None):
    """Run PGA with Gauss-IG gradient on the QAM-input MIMO diamond.

    `mi_evaluator(channel) -> float` returns the SFB MI at the current parameters.
    """
    project_frobenius_(channel, P)
    qam_sampler = _qam_channel_sampler_factory(channel.Nt, dtype=channel.dtype)

    mi_traj = []
    P1_re_traj, P1_im_traj, P2_re_traj, P2_im_traj = [], [], [], []

    def _record():
        mi = mi_evaluator(channel)
        mi_traj.append(mi)
        P1_re_traj.append(channel.P1_re.detach().cpu().clone())
        P1_im_traj.append(channel.P1_im.detach().cpu().clone())
        P2_re_traj.append(channel.P2_re.detach().cpu().clone())
        P2_im_traj.append(channel.P2_im.detach().cpu().clone())
        return mi

    mi0 = _record()
    print(f'  [Gauss-IG iter   0] MI={mi0:.4f}')

    for k in range(num_iters):
        grads = gauss_ig_grad_generic(channel, qam_sampler, n_samples,
                                      generator=generator, device=device)
        params = list(channel.parameters())
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.add_(g, alpha=step_size)
        project_frobenius_(channel, P)

        if (k + 1) % mi_eval_interval == 0 or (k + 1) == num_iters:
            mi = _record()
            print(f'  [Gauss-IG iter {k + 1:3d}] MI={mi:.4f}  '
                  f'||P||^2={float(channel.frobenius_norm_sq()):.3f}')

    return mi_traj, (P1_re_traj, P1_im_traj, P2_re_traj, P2_im_traj)
