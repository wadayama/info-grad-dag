# exp06-multipath-dag-pga

DSM-IG sanity check on the scalar linear Gaussian multipath DAG: constrained
PGA against the analytical baseline, with the score-drift ablation.
Corresponds to **Appendix E** of the journal manuscript; this experiment
first appeared in the ITW 2026 conference version.

## Setup

$V_1 = \eta_1 X + Z_1$, $V_2 = X + Z_2$, $Y = \eta_2 V_1 + V_2 + Z_3$
(all scalar, all Gaussian). Maximize $I(X;Y)$ over $(\eta_1, \eta_2)$
subject to $\eta_1^2 + \eta_2^2 \le 1$, starting from $(1.0,\, 0.0)$,
PGA step $0.1$, 35 iterations. Score networks are warm-start fine-tuned
(1{,}000 DSM steps at iteration 0, 200 per subsequent iteration), the VJP
gradient uses $10^5$ samples, and Stein calibration is applied to $s_Y$
at every iteration. The closed-form MI and gradient of the linear Gaussian
model serve as the analytical baseline.

## Run

```
uv run python dag_pga.py
```

Note: this is a self-contained ITW-era script (predating the
`run.py --config config.yaml` convention of exp01–exp04). It renders the
figure directly.

## Outputs

- `figures/fig_multipath_dag_pga_fully_learned.pdf` — MI vs. PGA iteration
  and parameter trajectories vs. the analytical baseline (the file included
  here is the exact figure used in the manuscript).
