# exp05-nonlinear-dsmig-pga

DSM-IG constrained MI maximization on the $d=m=8$ nonlinear multipath DAG,
with the score-drift ablation (with vs. without iterative score updates).
Corresponds to **Fig. 4 (Section VIII-B)** of the journal manuscript; this
experiment first appeared in the ITW 2026 conference version.

## Setup

$X \sim \mathcal N(\mathbf 0, I_8)$,
$Q_1 = \tanh(W_1 X) + Z_1$, $Q_2 = W_2 X + Z_2$, $Y = Q_1 + Q_2 + Z_3$,
$Z_i \sim \mathcal N(\mathbf 0, 0.09\,I_8)$. Both $W_1, W_2 \in \mathbb R^{8\times 8}$
are optimized from zero initialization under
$\|W_1\|_F^2 + \|W_2\|_F^2 \le 10$ (PGA step 0.05, 50 iterations).
MI is evaluated via the score-to-Fisher bridge
([sfblib](https://github.com/wadayama/sfblib)).

## Run

```
uv run python nonlinear_multipath_pga.py
```

Note: this is a self-contained ITW-era script (predating the
`run.py --config config.yaml` convention of exp01–exp04). It renders the
figure directly.

## Outputs

- `figures/fig_nonlinear_multipath_pga.pdf` — MI vs. PGA iteration, with and
  without iterative score updates (the file included here is the exact figure
  used in the manuscript).
