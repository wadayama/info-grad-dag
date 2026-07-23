# exp02-scalar-diamond

Reader-friendly Gauss-IG sanity check on a **scalar** ($d=1$) diamond DAG. Unlike the multivariate exp01 (which exercises the matrix moment estimators), this experiment is built for visual clarity: sweep one scalar parameter $b_1$ over a grid, plot the MI landscape and its derivative side by side, and overlay Gauss-IG estimates at two sample sizes to show convergence in a single figure.

## Setup

$X, V_1, V_2, Y \in \mathbb{R}$:
$$X \sim \mathcal N(0,1),\quad V_i = a_i X + Z_i,\ Z_i\sim\mathcal N(0,\sigma_i^2),\ i=1,2,$$
$$Y = b_1 V_1 + b_2 V_2 + Z_3,\quad Z_3\sim\mathcal N(0,\sigma_3^2).$$
$\eta = (a_1, a_2, b_1, b_2) \in \mathbb R^4$. Sweep $b_1$; keep $a_1, a_2, b_2, \sigma_i$ fixed.

## Run

```
uv run python run.py --config config.yaml
```

## Outputs

- `results/results.npz` — single source of truth (sweep curves, per-seed Gauss-IG estimates, off-optimum error-vs-N data).
- `figures/fig_scalar_diamond_sweep.pdf` — 2-panel: $I(b_1)$ on top, $\partial I/\partial b_1$ on bottom with analytical (line) and Gauss-IG (markers + band) overlaid.
- `figures/fig_error_vs_samples.pdf` — auxiliary log-log convergence at one off-optimum point.

## Pass criteria

1. Analytical autograd vs centered finite differences agrees within $10^{-4}$ max-abs.
2. The interior optimum $b_1^\star$ (grid argmax of $I$, quadratic-refined) lies inside the sweep range.
3. At the largest sweep $N$, the mean Gauss-IG curve over seeds matches the analytical $\partial I/\partial b_1$ to $\sim 1\%$ relative L2.
4. Both PDFs render at column width without overfull boxes; `notes/notes.pdf` compiles cleanly.
