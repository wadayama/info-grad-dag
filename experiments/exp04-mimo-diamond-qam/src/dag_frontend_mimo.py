"""Complex MIMO multipath diamond DAG, real-domain via I/Q stacking.

Channel:
  X in C^Nt (16-QAM, real-stacked to R^{2Nt}),
  V_i = H_i Phi(P_i X) + Z_i  (i = 1, 2),
  Y = V_1 + V_2 + Z_3,
  Z_i ~ CN(0, sigma_i^2 I_Nr).

Phi(.) is an optional per-real-component soft tanh clipper applied to the
precoder output u_i = P_i X (in real-stacked I/Q form). When the saturation
parameter u_sat is None, the clipper is disabled and the channel reduces to
the linear case V_i = H_i P_i X + Z_i.

I/Q stacking: a complex matrix M = A + jB ∈ C^{m×n} is represented as
  M_tilde = [[A, -B], [B, A]] ∈ R^{2m × 2n}
so that for x = x_R + j x_I in C^n stacked as x_tilde = [x_R; x_I] ∈ R^{2n},
M x in C^m corresponds to M_tilde x_tilde in R^{2m}, and complex matrix products
satisfy (HP)_tilde = H_tilde P_tilde. The clipper is applied element-wise on the
real-stacked vector, which is equivalent to two independent I-channel and
Q-channel saturations (the standard physical model for I/Q DACs).

Per-real-dim noise convention: sigma_i is the std of each real noise component.
Then sigma_eff_sq = sigma_1^2 + sigma_2^2 + sigma_3^2 is the per-real-dim total
noise variance after Y = V_1 + V_2 + Z_3 (the three Gaussians sum).
"""
import math

import numpy as np
import torch
import torch.nn as nn


def _build_complex_iq_block(A, B):
    """[[A, -B], [B, A]] for real A, B of the same shape."""
    top = torch.cat([A, -B], dim=1)
    bot = torch.cat([B,  A], dim=1)
    return torch.cat([top, bot], dim=0)


def _complex_to_iq_matrix(M_complex, dtype=torch.float64):
    """Complex M (numpy) -> real I/Q-stacked block tensor."""
    A = torch.tensor(M_complex.real, dtype=dtype)
    B = torch.tensor(M_complex.imag, dtype=dtype)
    return _build_complex_iq_block(A, B)


def generate_rayleigh_channel(Nr, Nt, seed):
    """Single complex Rayleigh fading realization, CN(0, 1/Nt) entries."""
    rng = np.random.default_rng(seed)
    real = rng.normal(0.0, 1.0, size=(Nr, Nt)) / math.sqrt(2.0 * Nt)
    imag = rng.normal(0.0, 1.0, size=(Nr, Nt)) / math.sqrt(2.0 * Nt)
    return real + 1j * imag


def _apply_clipper(u, u_sat):
    """Element-wise soft tanh clipper on real-stacked vector u.

    u_sat None or non-finite -> identity.
    """
    if u_sat is None or (isinstance(u_sat, float) and not math.isfinite(u_sat)):
        return u
    return u_sat * torch.tanh(u / u_sat)


class MIMODiamondDAG(nn.Module):
    """Complex MIMO multipath diamond. Optimizable per-path precoders P_1, P_2.

    If u_sat is given (finite positive float), a per-real-component soft tanh
    clipper Phi(u) = u_sat * tanh(u / u_sat) is applied to the precoder output
    on both branches before propagation through H_i. u_sat=None disables the
    clipper.
    """

    def __init__(self, Nt, Nr, sigma1, sigma2, sigma3,
                 H1_complex, H2_complex, u_sat=None, dtype=torch.float64):
        super().__init__()
        self.Nt = Nt
        self.Nr = Nr
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.sigma3 = sigma3
        self.u_sat = u_sat
        self.dtype = dtype

        # Fixed channels as I/Q-stacked real buffers.
        self.register_buffer('H1_tilde', _complex_to_iq_matrix(H1_complex, dtype=dtype))
        self.register_buffer('H2_tilde', _complex_to_iq_matrix(H2_complex, dtype=dtype))

        # Optimizable precoders, real and imaginary parts separately.
        self.P1_re = nn.Parameter(torch.zeros(Nt, Nt, dtype=dtype))
        self.P1_im = nn.Parameter(torch.zeros(Nt, Nt, dtype=dtype))
        self.P2_re = nn.Parameter(torch.zeros(Nt, Nt, dtype=dtype))
        self.P2_im = nn.Parameter(torch.zeros(Nt, Nt, dtype=dtype))

    def _P_tilde(self, P_re, P_im):
        return _build_complex_iq_block(P_re, P_im)

    def forward(self, x):
        """x: (B, 2*Nt) real-stacked QAM input. Returns y: (B, 2*Nr)."""
        P1 = self._P_tilde(self.P1_re, self.P1_im)   # (2Nt, 2Nt)
        P2 = self._P_tilde(self.P2_re, self.P2_im)
        u1 = x @ P1.T                                 # (B, 2Nt) precoded
        u2 = x @ P2.T
        u1 = _apply_clipper(u1, self.u_sat)
        u2 = _apply_clipper(u2, self.u_sat)
        B = x.shape[0]
        z1 = torch.randn(B, 2 * self.Nr, device=x.device, dtype=self.dtype) * self.sigma1
        z2 = torch.randn(B, 2 * self.Nr, device=x.device, dtype=self.dtype) * self.sigma2
        z3 = torch.randn(B, 2 * self.Nr, device=x.device, dtype=self.dtype) * self.sigma3
        V1 = u1 @ self.H1_tilde.T + z1
        V2 = u2 @ self.H2_tilde.T + z2
        return V1 + V2 + z3

    def make_const_copy(self):
        """Buffer-only twin used by SFB MI evaluation.

        Stores P_i and H_i separately (rather than the linear product
        H_eff = H1 P1 + H2 P2) so that the clipper Phi can sit between them
        also in the const path. Also propagates u_sat.
        """
        P1 = self._P_tilde(self.P1_re, self.P1_im).detach().clone()
        P2 = self._P_tilde(self.P2_re, self.P2_im).detach().clone()
        H1 = self.H1_tilde.detach().clone()
        H2 = self.H2_tilde.detach().clone()
        return MIMODiamondDAGConst(P1, P2, H1, H2, self.d, self.m,
                                   self.sigma_eff_sq, self.u_sat)

    def frobenius_norm_sq(self):
        return (self.P1_re.pow(2).sum() + self.P1_im.pow(2).sum()
                + self.P2_re.pow(2).sum() + self.P2_im.pow(2).sum())

    @property
    def sigma_eff_sq(self):
        return self.sigma1 ** 2 + self.sigma2 ** 2 + self.sigma3 ** 2

    @property
    def d(self):
        return 2 * self.Nt

    @property
    def m(self):
        return 2 * self.Nr


class MIMODiamondDAGConst(nn.Module):
    """Frozen, buffer-only frontend f(X) = H1 Phi(P1 X) + H2 Phi(P2 X) for SFB.

    With u_sat=None the clipper Phi is disabled and the frontend collapses to
    the linear f(X) = (H1 P1 + H2 P2) X.
    """

    def __init__(self, P1_tilde, P2_tilde, H1_tilde, H2_tilde,
                 d, m, sigma_eff_sq, u_sat=None):
        super().__init__()
        self.register_buffer('P1_tilde', P1_tilde)
        self.register_buffer('P2_tilde', P2_tilde)
        self.register_buffer('H1_tilde', H1_tilde)
        self.register_buffer('H2_tilde', H2_tilde)
        self._d = d
        self._m = m
        self._sigma_eff_sq = sigma_eff_sq
        self.u_sat = u_sat

    def forward(self, x):
        u1 = x @ self.P1_tilde.T
        u2 = x @ self.P2_tilde.T
        u1 = _apply_clipper(u1, self.u_sat)
        u2 = _apply_clipper(u2, self.u_sat)
        return u1 @ self.H1_tilde.T + u2 @ self.H2_tilde.T

    @property
    def sigma_eff_sq(self):
        return self._sigma_eff_sq

    @property
    def d(self):
        return self._d

    @property
    def m(self):
        return self._m
