# TREIM

Official implementation of **"Influence Maximization under Unknown Topology via Temporal Response Evidence" (TREIM)**.

TREIM selects seed nodes solely from a single node-state time series and a seed budget, without reading the underlying network edge list.

## Quick Start

From the directory containing `treim.py` (Python 3.10 or 3.11 recommended), install dependencies and run:

```bash
python -m pip install -r requirements.txt
python treim.py --dataset ca_hepth --k 200 --seed 20261007
```

- `--k`: seed budget.
- `--seed`: random seed controlling stochastic greedy sampling.

The script prints the selected node IDs to the terminal in selection order and automatically removes temporary score matrices upon completion.

## Datasets

Each dataset directory under `data/<dataset>/` contains two files:

- `states.npy`: observed node-state time series used as input to TREIM.
- `graph.edgelist`: underlying ground-truth network (used only for evaluation, not read during seed selection).

| Dataset | `--dataset` | Nodes ($N$) |
| --- | --- | ---: |
| NetScience | `netscience` | 1,461 |
| PowerGrid | `power_grid` | 4,941 |
| Facebook | `facebook` | 5,908 |
| ca-HepTh | `ca_hepth` | 9,877 |
| Digg | `digg` | 279,631 |

## Method Overview

1. **Candidate pool pruning**: Compute within-step relative source activity from node state ranks and retain the top $\min(N, 5k)$ nodes by cumulative activity as the candidate pool, while keeping all $N$ nodes as targets.
2. **Temporal response evidence extraction**: Across all ordered time pairs in the observation window, extract conditional responses, target background responses, and total source support from normalized positive target increments.
3. **Uncertainty-aware coverage scoring**: Apply symmetric Jeffreys half-count Beta smoothing and a normal approximation to excess responses, compute conservative and optimistic score components (using the 95th percentile of the standard normal distribution by default), and average them into continuous coverage scores.
4. **Scalable seed selection**: Update target coverage states via a noisy-OR set-coverage surrogate and select seeds by marginal gain using stochastic greedy selection ($\varepsilon = 0.001$).