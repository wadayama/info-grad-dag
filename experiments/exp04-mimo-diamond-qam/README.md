# exp04-mimo-diamond-qam

Gauss-IG demonstration on a complex MIMO multipath diamond DAG with 16-QAM input — a wireless-realistic, larger-scale exercise of the lightweight estimator established in §VIII-E.

## Setup
$X \in \mathbb{C}^{N_t}$, $X_k \sim$ Uniform(16-QAM), $N_t = N_r = 4$.
$$V_i = H_i P_i X + Z_i,\ Z_i \sim \mathcal{CN}(0, \sigma_i^2 I),\ i=1,2;\quad Y = V_1 + V_2 + Z_3.$$
Implemented in real form via I/Q stacking. Optimizable: $P_1, P_2 \in \mathbb{C}^{N_t \times N_t}$. Constraint: $\|P_1\|_F^2 + \|P_2\|_F^2 \le 10$. PGA step 0.05, 50 iter, MI evaluated at iters $\{0,5,\dots,50\}$ via SFB.

## Run
```
uv run python run.py --config config.yaml
```

## Outputs
- `results/results.npz` — all trajectories + baselines.
- `figures/fig_mimo_qam_diamond_pga.pdf` — Gauss-IG PGA + no-precoder baseline + 16-QAM ceiling.

## Pass criteria
1. Gauss-IG runs on all 5 seeds without NaN / no Tikhonov ridge needed.
2. Final $\|P_1\|_F^2+\|P_2\|_F^2 \approx 10$ (constraint binds).
3. Final MI exceeds no-precoder baseline; remains below 16-QAM ceiling.
