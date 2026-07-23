"""Gauss-IG estimator: matrix moment matching + stop-grad surrogate VJP."""
import torch


def estimate_moments(x, y):
    """Returns (Sigma, A, Sigma_c) — empirical Gaussian-surrogate moments.

    Sigma   = (1/N) Y^T Y   (zero-mean Y assumed)
    A       = (Y^T X / N) (X^T X / N)^{-1}
    Sigma_c = (1/N) (Y - X A^T)^T (Y - X A^T)
    """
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


def gauss_ig_grad(channel, x, z1, z2, z3):
    """Compute Gauss-IG estimate of grad I(eta) for a DiamondDAG.

    Forward-samples Y with autograd through eta, computes empirical moments
    on detached (x, y), forms detached score difference v, and runs the
    surrogate-loss VJP L = -mean(<v, y>) so that grad eta L = -grad I.

    Returns flattened gradient as concatenation of (gA1, gA2, gB1, gB2).vec().
    """
    for p in channel.parameters():
        if p.grad is not None:
            p.grad.zero_()
    y = channel.forward(x, z1, z2, z3)
    with torch.no_grad():
        Sigma, A, Sigma_c = estimate_moments(x, y)
        v = score_diff(x, y, Sigma, A, Sigma_c)
    loss = -(v.detach() * y).sum(dim=1).mean()
    loss.backward()
    return (-channel.A1.grad.detach().clone(),
            -channel.A2.grad.detach().clone(),
            -channel.B1.grad.detach().clone(),
            -channel.B2.grad.detach().clone())
