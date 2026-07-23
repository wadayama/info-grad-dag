# exp01-diamond-gauss-ig

Sanity check for the **Gauss-IG** estimator (Section VI of the TWC manuscript)
on a multivariate, fully Gaussian, four-node diamond DAG. Because the joint
$(X, Y)$ is jointly Gaussian, Corollary 1 predicts that Gauss-IG returns the
exact information gradient in the population limit, and Proposition S1
predicts $\mathcal O(N^{-1/2})$ Monte Carlo convergence of the moment-based
estimator.

## Setup

$X \in \mathbb{R}^d$, $V_1, V_2 \in \mathbb{R}^d$, $Y \in \mathbb{R}^d$:
$$X \sim \mathcal N(\mathbf 0, I_d),\quad V_i = A_i X + Z_i,\ Z_i \sim \mathcal N(0, \sigma_i^2 I_d),\ i=1,2,$$
$$Y = B_1 V_1 + B_2 V_2 + Z_3,\quad Z_3 \sim \mathcal N(0, \sigma_3^2 I_d).$$

Internal parameters $\eta = \mathrm{vec}(A_1, A_2, B_1, B_2) \in \mathbb{R}^{4d^2}$.
Default $d=4$ gives $|\eta| = 64$.

## Run

From this directory:

```
uv run python run.py --config config.yaml
```

## Outputs

- `results/results.npz` — single source of truth for the figures.
- `figures/fig_gradient_comparison.pdf` — analytical vs Gauss-IG components, largest $N$, seed 0.
- `figures/fig_error_vs_samples.pdf` — relative L2 error and $1-\cos$ vs $N$, log-log.

## Pass criteria (encoded in run.py)

1. Analytical gradient (autograd through closed-form $I(\eta)$) matches centered
   finite differences within $10^{-4}$ max-abs.
2. At the largest $N$, mean cosine similarity over seeds $> 0.999$ and mean
   relative L2 error $< 0.01$.
3. Both error curves trend toward zero with slope close to $-1/2$ in log-log.
