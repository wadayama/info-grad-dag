# exp03-nonlinear-pga

Compare DSM-IG and Gauss-IG PGA trajectories on the 8-dim nonlinear multipath DAG used in TWC manuscript §VIII-C. Same DAG, same constraint, same step schedule, same MI evaluation; only the gradient estimator differs.

The Gauss-IG Gaussian-surrogate assumption is mathematically violated by the $\tanh(W_1 X)$ branch, so the question of whether Gauss-IG is still useful in this regime is purely empirical. The note reports the observed trajectories without prejudgment.

## Setup
$Y = \tanh(W_1 X) + W_2 X + Z_\mathrm{eff}$, $X \sim \mathcal N(0, I_8)$, $Z_\mathrm{eff} \sim \mathcal N(0, 0.27\, I_8)$ (= $Z_1+Z_2+Z_3$ with $\sigma_i = 0.3$). Constraint $\|W_1\|_F^2 + \|W_2\|_F^2 \le 10$. PGA: step 0.05, 50 iter, init $W_1 = W_2 = 0$. MI evaluated at iters $\{0,5,10,\dots,50\}$ via score-to-Fisher bridge (`sfblib`), identical for both branches. 5 seeds; mean $\pm 1\sigma$.

## Run
```
uv run python run.py --config config.yaml
```

## Outputs
- `results/results.npz` — single source of truth.
- `figures/fig_nonlinear_pga_comparison.pdf` — MI vs PGA iter, both branches.

## Pass criteria
1. DSM-IG seed-0 trajectory matches the existing manuscript Fig. 6 *w/ score update* curve.
2. Gauss-IG runs end-to-end on all 5 seeds without numerical errors.
3. Both curves render at column width without overfull boxes.
