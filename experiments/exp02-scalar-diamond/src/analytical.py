"""Closed-form MI and analytical gradient for the linear-Gaussian diamond DAG."""
import torch


def compute_mi(A1, A2, B1, B2, sigma1, sigma2, sigma3):
    d = A1.shape[0]
    G = B1 @ A1 + B2 @ A2
    eye_d = torch.eye(d, dtype=A1.dtype, device=A1.device)
    Sigma_eff = (sigma1 ** 2) * (B1 @ B1.T) + (sigma2 ** 2) * (B2 @ B2.T) + (sigma3 ** 2) * eye_d
    Sigma_Y = G @ G.T + Sigma_eff
    _, ld_y = torch.linalg.slogdet(Sigma_Y)
    _, ld_eff = torch.linalg.slogdet(Sigma_eff)
    return 0.5 * (ld_y - ld_eff)


def analytical_gradient(A1, A2, B1, B2, sigma1, sigma2, sigma3):
    A1_ = A1.detach().clone().requires_grad_(True)
    A2_ = A2.detach().clone().requires_grad_(True)
    B1_ = B1.detach().clone().requires_grad_(True)
    B2_ = B2.detach().clone().requires_grad_(True)
    mi = compute_mi(A1_, A2_, B1_, B2_, sigma1, sigma2, sigma3)
    mi.backward()
    return mi.item(), A1_.grad.detach().clone(), A2_.grad.detach().clone(), \
           B1_.grad.detach().clone(), B2_.grad.detach().clone()


def finite_difference_gradient(A1, A2, B1, B2, sigma1, sigma2, sigma3, eps=1e-5):
    """Centered finite differences on closed-form MI. For self-test only."""
    params = [A1.detach().clone(), A2.detach().clone(),
              B1.detach().clone(), B2.detach().clone()]
    grads = []
    for idx in range(4):
        P = params[idx]
        gp = torch.zeros_like(P)
        flat_P = P.view(-1)
        flat_g = gp.view(-1)
        for k in range(flat_P.numel()):
            orig = flat_P[k].item()
            flat_P[k] = orig + eps
            mi_p = compute_mi(*params,
                              sigma1=sigma1, sigma2=sigma2, sigma3=sigma3).item()
            flat_P[k] = orig - eps
            mi_m = compute_mi(*params,
                              sigma1=sigma1, sigma2=sigma2, sigma3=sigma3).item()
            flat_P[k] = orig
            flat_g[k] = (mi_p - mi_m) / (2 * eps)
        grads.append(gp)
    return tuple(grads)
