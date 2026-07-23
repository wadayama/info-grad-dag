"""16-QAM constellation generator and reproducible batch sampler.

Real-stacked I/Q convention: output shape (B, 2*Nt) with the first Nt entries
being the in-phase components I_1..I_Nt and the next Nt the quadrature
components Q_1..Q_Nt. This matches the I/Q stacking used by `MIMODiamondDAG`.

Unit average symbol power: E[|x_k|^2] = 1 per complex symbol, so the per-real-dim
variance is 0.5.
"""
import torch


def qam16_constellation(dtype=torch.float64):
    """Returns the 16 unit-power 16-QAM lattice points as (16, 2) (I, Q)."""
    levels = [-3.0, -1.0, 1.0, 3.0]
    pts = []
    for a in levels:
        for b in levels:
            pts.append([a, b])
    return torch.tensor(pts, dtype=dtype) / (10.0 ** 0.5)


def sample_qam16(B, Nt, generator, dtype=torch.float64):
    """Draw B i.i.d. QAM-16 vectors of length Nt; return real-stacked (B, 2*Nt)."""
    points = qam16_constellation(dtype=dtype)
    idx = torch.randint(0, 16, (B, Nt), generator=generator)
    selected = points[idx]                      # (B, Nt, 2)
    I = selected[..., 0]                        # (B, Nt)
    Q = selected[..., 1]                        # (B, Nt)
    return torch.cat([I, Q], dim=1)             # (B, 2*Nt)
