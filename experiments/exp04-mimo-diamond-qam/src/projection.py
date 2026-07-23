"""Generic Frobenius-budget projection for any channel exposing
`frobenius_norm_sq()` returning the squared Frobenius norm of all optimizable
matrices summed."""
import math

import torch


def project_frobenius_(channel, P_total):
    """In-place projection: scale all parameters uniformly until the joint
    squared Frobenius norm equals P_total (no-op if already inside)."""
    with torch.no_grad():
        norm_sq = float(channel.frobenius_norm_sq())
        if norm_sq > P_total and norm_sq > 0:
            scale = math.sqrt(P_total / norm_sq)
            for p in channel.parameters():
                p.mul_(scale)
