"""Generic Gauss-IG gradient + PGA loop for an arbitrary nn.Module DAG.

`estimate_moments` and `score_diff` are taken verbatim from
experiments/exp01-diamond-gauss-ig/src/gauss_ig.py (their math is generic).

`gauss_ig_grad_generic` is the new piece: it takes any nn.Module `channel` together
with a sampler that returns (x, y) with autograd flowing through y to channel
parameters. After the surrogate VJP loss backward, it returns one gradient tensor
per parameter in channel.parameters() iteration order.
"""
import torch


def estimate_moments(x, y):
    """Gaussian-surrogate moments. (x, y) zero-mean assumed."""
    n = x.shape[0]
    Sigma_xx = (x.T @ x) / n
    Sigma_yx = (y.T @ x) / n
    Sigma_yy = (y.T @ y) / n
    A = Sigma_yx @ torch.linalg.inv(Sigma_xx)
    resid = y - x @ A.T
    Sigma_c = (resid.T @ resid) / n
    return Sigma_yy, A, Sigma_c


def score_diff(x, y, Sigma, A, Sigma_c):
    """v_i = -Sigma_c^{-1}(y_i - A x_i) + Sigma^{-1} y_i = s_{Y|X} - s_Y."""
    resid = y - x @ A.T
    score_cond = torch.linalg.solve(Sigma_c, resid.T).T
    score_marg = torch.linalg.solve(Sigma, y.T).T
    return -score_cond + score_marg


def gauss_ig_grad_generic(channel, sampler, n_samples, *, generator=None, device=None):
    """Compute one Gauss-IG gradient estimate for a generic nn.Module channel.

    `sampler(channel, n_samples, generator, device) -> (x, y)` must:
      - return tensors x of shape (N, d_X) and y of shape (N, d_Y),
      - keep y connected to channel.parameters() through autograd
        (so that loss.backward() populates p.grad for each parameter).

    Returns: list of tensors [g for p in channel.parameters()] in iteration order,
    each with the same shape as p, encoding the estimated gradient of I(X;Y) wrt p.
    """
    for p in channel.parameters():
        if p.grad is not None:
            p.grad.zero_()

    x, y = sampler(channel, n_samples, generator, device)

    with torch.no_grad():
        Sigma, A, Sigma_c = estimate_moments(x.detach(), y.detach())
        v = score_diff(x.detach(), y.detach(), Sigma, A, Sigma_c)

    loss = -(v.detach() * y).sum(dim=1).mean()
    loss.backward()
    return [-p.grad.detach().clone() for p in channel.parameters()]
