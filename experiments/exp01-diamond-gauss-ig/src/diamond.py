"""Multivariate diamond DAG: X -> (V1, V2) -> Y, fully Gaussian."""
import torch
import torch.nn as nn


class DiamondDAG(nn.Module):
    def __init__(self, d, sigma1, sigma2, sigma3,
                 A1_init, A2_init, B1_init, B2_init,
                 dtype=torch.float64):
        super().__init__()
        self.d = d
        self.A1 = nn.Parameter(A1_init.to(dtype).clone())
        self.A2 = nn.Parameter(A2_init.to(dtype).clone())
        self.B1 = nn.Parameter(B1_init.to(dtype).clone())
        self.B2 = nn.Parameter(B2_init.to(dtype).clone())
        self.register_buffer('sigma1', torch.tensor(sigma1, dtype=dtype))
        self.register_buffer('sigma2', torch.tensor(sigma2, dtype=dtype))
        self.register_buffer('sigma3', torch.tensor(sigma3, dtype=dtype))

    def forward(self, x, z1, z2, z3):
        v1 = x @ self.A1.T + self.sigma1 * z1
        v2 = x @ self.A2.T + self.sigma2 * z2
        y = v1 @ self.B1.T + v2 @ self.B2.T + self.sigma3 * z3
        return y

    def sample(self, n, generator):
        d = self.d
        device = self.A1.device
        dtype = self.A1.dtype
        x = torch.randn(n, d, generator=generator, device=device, dtype=dtype)
        z1 = torch.randn(n, d, generator=generator, device=device, dtype=dtype)
        z2 = torch.randn(n, d, generator=generator, device=device, dtype=dtype)
        z3 = torch.randn(n, d, generator=generator, device=device, dtype=dtype)
        y = self.forward(x, z1, z2, z3)
        return x, z1, z2, z3, y


def build_init(d, A1_seed, A2_seed, B1_scale, B2_scale, dtype=torch.float64):
    g1 = torch.Generator()
    g1.manual_seed(A1_seed)
    g2 = torch.Generator()
    g2.manual_seed(A2_seed)
    A1 = torch.randn(d, d, generator=g1, dtype=dtype) / (d ** 0.5)
    A2 = torch.randn(d, d, generator=g2, dtype=dtype) / (d ** 0.5)
    B1 = B1_scale * torch.eye(d, dtype=dtype)
    B2 = B2_scale * torch.eye(d, dtype=dtype)
    return A1, A2, B1, B2
