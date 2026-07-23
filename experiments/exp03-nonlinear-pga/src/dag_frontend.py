"""8-dim nonlinear multipath DAG frontend (ported from the ITW-era
script, now included as experiments/exp05-nonlinear-dsmig-pga).

  Y = frontend(X) + Z_eff,
  frontend(X) = tanh(W1 X) + W2 X,
  Z_eff = Z_1 + Z_2 + Z_3 ~ N(0, sigma_eff^2 I_m), sigma_eff^2 = sigma_1^2+sigma_2^2+sigma_3^2.

W_1, W_2 are nn.Parameters (both optimizable). The 'Const' variant is for SFB MI evaluation
where we want the frontend to be a buffer-only module.
"""
import math
import torch
import torch.nn as nn


class DAGFrontend(nn.Module):
    def __init__(self, d, m, sigma1, sigma2, sigma3, dtype=torch.float32):
        super().__init__()
        self.d = d
        self.m = m
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.sigma3 = sigma3
        self.W1 = nn.Parameter(torch.zeros(m, d, dtype=dtype))
        self.W2 = nn.Parameter(torch.zeros(m, d, dtype=dtype))

    def forward(self, x):
        return torch.tanh(x @ self.W1.T) + x @ self.W2.T

    @property
    def sigma_eff_sq(self):
        return self.sigma1 ** 2 + self.sigma2 ** 2 + self.sigma3 ** 2

    @property
    def sigma_eff(self):
        return math.sqrt(self.sigma_eff_sq)


class DAGFrontendConst(nn.Module):
    """Buffer-only frontend, used by sfblib SFB evaluation (no nn.Parameter)."""
    def __init__(self, W1_data, W2_data):
        super().__init__()
        self.register_buffer('W1', W1_data.detach().clone())
        self.register_buffer('W2', W2_data.detach().clone())

    def forward(self, x):
        return torch.tanh(x @ self.W1.T) + x @ self.W2.T


def project_frobenius_(channel, P):
    """In-place projection onto ||W1||_F^2 + ||W2||_F^2 <= P."""
    with torch.no_grad():
        norm_sq = channel.W1.norm() ** 2 + channel.W2.norm() ** 2
        if norm_sq.item() > P:
            scale = math.sqrt(P / norm_sq.item())
            channel.W1.mul_(scale)
            channel.W2.mul_(scale)


def make_sampler_x(d):
    """Sampler factory matching sfblib's expected signature."""
    def sampler_x(B, dev):
        return torch.randn(B, d, device=dev)
    return sampler_x
