# info-grad-dag

Experiment code for the paper:

> T. Wadayama, **"Information-Gradient Framework for End-to-End Mutual
> Information Maximization in Wireless Communications,"** submitted to
> *IEEE Transactions on Machine Learning in Communications and Networking
> (TMLCN)*, 2026.

The paper develops an exact score-function identity for the gradient of
end-to-end mutual information in stochastic DAGs, and two score estimators
that plug into it: **DSM-IG** (neural, via denoising score matching) and
**Gauss-IG** (training-free, via closed-form moment matching). This
repository contains the code, configurations, raw results, and figures for
every experiment in the paper.

Conference/preprint versions:
[ITW 2026](https://arxiv.org/abs/2601.01789) (DAG framework),
EUSIPCO 2026 (single-stage case). MI evaluation uses the score-to-Fisher
bridge library [sfblib](https://github.com/wadayama/sfblib).

## Experiments ↔ paper mapping

| Folder | Paper | Content |
|---|---|---|
| `experiments/exp01-diamond-gauss-ig` | (not in paper) | Multivariate diamond DAG Gauss-IG sanity check (bonus material) |
| `experiments/exp02-scalar-diamond` | Fig. 5, §VIII-C | Scalar diamond DAG: Gauss-IG vs. analytical gradient sweep |
| `experiments/exp03-nonlinear-pga` | Figs. 4 & 6, §VIII-B/D | $d=8$ nonlinear multipath DAG: Gauss-IG vs. DSM-IG PGA; gradient-step benchmark |
| `experiments/exp04-mimo-diamond-qam` | Fig. 7, §VIII-E | $4\times4$ complex MIMO multipath diamond, 16-QAM input, TX soft clipper |
| `experiments/exp05-nonlinear-dsmig-pga` | Fig. 4, §VIII-B | DSM-IG score-drift ablation on the nonlinear multipath DAG (ITW-era script) |
| `experiments/exp06-multipath-dag-pga` | Appendix E | DSM-IG PGA on the linear multipath DAG vs. analytical baseline (ITW-era script) |

Each experiment folder contains its own `README.md`, the exact
configuration used (`config.yaml` where applicable), the raw results
(`results/results.npz`), and the figure PDFs as used in the manuscript.

## Setup

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/wadayama/info-grad-dag.git
cd info-grad-dag
uv sync
```

This installs numpy, matplotlib, pyyaml, torch, and
[sfblib](https://github.com/wadayama/sfblib) (fetched from GitHub).

## Running an experiment

From the repository root:

```
cd experiments/exp02-scalar-diamond
uv run python run.py --config config.yaml
```

(For exp05/exp06, run the script directly; see their READMEs.)

Results are written to `results/` and figures to `figures/` inside each
experiment folder. All figures in the paper were produced by these scripts
from actual runs; the committed `results.npz` files are the raw outputs
backing the published figures. (exp04 uses a multi-step pipeline — see its
README.)

## Reproducibility notes

All experiments fix their random seeds. Re-running on the same platform
class (macOS/arm64, CPU) with newer library versions (torch 2.11 → 2.13,
numpy 2.4 → 2.5) reproduces the committed results as follows:

- **exp01**: bit-exact.
- **exp02**: max relative deviation ≤ 1e-12 (floating-point noise).
- **exp03**: MI trajectories reproduce (headline values 8.549 ± 0.021 /
  8.555 ± 0.010 nat match the paper); only wall-clock timing arrays are
  machine-dependent.
- **exp04**: PGA trajectories and the (deterministic) Gauss-surrogate
  bound arrays reproduce exactly; SFB-based MI evaluations involve
  score-network training inside the evaluator, so those absolute MI
  values may vary by a few hundredths of a nat across torch versions
  (well inside the ±0.04 nat seed spread). Wall-clock arrays are
  machine-dependent.
- **exp05**: with score updates MI reaches ≈ 8.5 nat and without them
  it stalls at ≈ 0, as in the paper; the exact per-iteration values
  vary slightly with the torch version (DSM training).
- **exp06**: PGA with score fine-tuning tracks the analytical optimum
  (0.327 vs. 0.328 nat) and the no-update ablation stalls at a
  suboptimal point, as in the paper.

The ITW-era scripts (exp05/exp06) write their figure into the current
directory; the committed `figures/` copies are the exact manuscript
versions.

## License

MIT — see [LICENSE](LICENSE).
