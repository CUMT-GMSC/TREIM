"""TREIM: seed selection from node-state time series alone."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import norm
from threadpoolctl import threadpool_limits


def source_activity(states):
    """Within-time percentile ranks; break ties by node ID."""
    n, t = states.shape
    nodes = np.arange(n)
    ranks = np.arange(n, dtype=np.float32) / float(max(n - 1, 1))
    source = np.empty((n, t), dtype=np.float32)
    for i in range(t):
        order = np.lexsort((nodes, states[:, i]))
        source[order, i] = ranks
    return source


def target_response(states):
    growth = np.zeros_like(states, dtype=np.float32)
    growth[:, 1:] = states[:, 1:] - states[:, :-1]
    positive = np.maximum(growth, 0.0)
    scale = np.maximum(np.percentile(positive, 95.0, axis=0, keepdims=True), 1e-8)
    return np.clip(positive / scale, 0.0, 1.0).astype(np.float32)


def beta_moments(success, total):
    """Symmetric half-count smoothing of a soft response proportion."""
    success = np.asarray(success, dtype=np.float64)
    alpha = success + 0.5
    beta = np.asarray(total, dtype=np.float64) - success + 0.5
    count = alpha + beta
    return alpha / count, (alpha * beta) / (count * count * (count + 1.0))


class CoverageScores:
    """Full-history response evidence and candidate-to-target scores."""

    def __init__(self, source, response):
        self.source = source
        self.response = response
        self.n, self.t = source.shape
        self.support = np.zeros(self.n, dtype=np.float32)
        background = np.zeros(self.n, dtype=np.float32)
        # Every observed pair of times t < tau contributes once.
        for lag in range(1, self.t):
            self.support += np.sum(source[:, :-lag], axis=1)
            background += np.sum(response[:, lag:], axis=1)

        count = float(self.t * (self.t - 1) // 2)
        max_support = max(float(np.max(self.support)), 1e-8)
        self.effective = (count * self.support / max_support).astype(np.float32)
        self.reliability = np.clip(self.effective / count, 0.0, 1.0).astype(np.float32)
        self.base_mean, self.base_var = beta_moments(np.clip(background, 0, count), count)
        self.z = float(norm.ppf(0.95))

    def rows(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        evidence = np.zeros((len(ids), self.n), dtype=np.float32)
        for lag in range(1, self.t):
            evidence += self.source[ids, :-lag] @ self.response[:, lag:].T

        support = self.support[ids, None]
        fraction = np.divide(
            np.clip(evidence, 0.0, support), np.maximum(support, 1e-12),
            out=np.zeros_like(evidence), where=support > 1e-12,
        )
        trials = self.effective[ids, None]
        successes = np.clip(fraction * trials, 0.0, trials)
        mean, var = beta_moments(successes, trials)
        mu = mean - self.base_mean[None, :]
        sigma = np.sqrt(np.maximum(var + self.base_var[None, :], 1e-12))
        p_positive = norm.cdf(mu / sigma).astype(np.float32)
        rho = self.reliability[ids, None]
        conservative = np.maximum(0.0, mu).astype(np.float32) * p_positive * rho
        optimistic = np.maximum(0.0, mu + self.z * sigma).astype(np.float32) * rho
        scores = np.clip(0.5 * (conservative + optimistic), 0.0, 1.0)
        scores[self.effective[ids] <= 1e-12, :] = 0.0
        # Candidate rows are ordered by activity, not by target ID.
        scores[np.arange(len(ids)), ids] = 0.0
        return scores


def stochastic_greedy(rows, candidates, k, seed, epsilon=0.001):
    """Sample without replacement each round; maximize marginal noisy-or coverage."""
    m, n = rows.shape
    cap = max(1, math.ceil((m / float(k)) * math.log(1.0 / epsilon)))
    rng = np.random.default_rng(seed)
    remaining = np.arange(m, dtype=np.int64)
    coverage = np.zeros(n, dtype=np.float32)
    selected = []
    for _ in range(k):
        sample = rng.choice(remaining, size=min(cap, remaining.size), replace=False)
        block = np.asarray(rows[sample], dtype=np.float32)
        gains = np.sum(block * (1.0 - coverage)[None, :], axis=1, dtype=np.float64) / n
        tied = sample[gains == np.max(gains)]
        best = tied[np.argmin(candidates[tied])]
        coverage = 1.0 - (1.0 - coverage) * (1.0 - rows[best])
        selected.append(int(candidates[best]))
        remaining = remaining[remaining != best]
    return selected


def select_seeds(states, k, seed=20261007, batch_size=64):
    """Return k zero-based node IDs in selection order. Rows are nodes, columns are times."""
    states = np.asarray(states, dtype=np.float32)
    if states.ndim != 2 or states.shape[1] < 2 or not np.isfinite(states).all():
        raise ValueError("Expected a finite N x T state matrix with T >= 2.")
    n = states.shape[0]
    if not 1 <= k <= n or batch_size < 1:
        raise ValueError("Require 1 <= k <= N and a positive batch size.")
    source = source_activity(states)
    activity = source.sum(axis=1, dtype=np.float64)
    nodes = np.arange(n, dtype=np.int32)
    candidates = np.lexsort((nodes, -activity))[:min(n, 5 * k)].astype(np.int32)
    scorer = CoverageScores(source, target_response(states))
    # Disk-backed scores keep the working set bounded on large networks.
    with TemporaryDirectory(prefix="treim_") as tmp, threadpool_limits(limits=8, user_api="blas"):
        rows = np.lib.format.open_memmap(
            str(Path(tmp) / "scores.npy"), mode="w+", dtype=np.float32, shape=(len(candidates), n)
        )
        try:
            for i in range(0, len(candidates), batch_size):
                rows[i:i + batch_size] = scorer.rows(candidates[i:i + batch_size])
            rows.flush()
            return stochastic_greedy(rows, candidates, k, seed)
        finally:
            rows._mmap.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=(
        "netscience", "power_grid", "facebook", "ca_hepth", "digg"
    ))
    parser.add_argument("--k", type=int, required=True, help="seed budget")
    parser.add_argument("--seed", type=int, default=20261007, help="random generator seed")
    parser.add_argument("--batch-size", type=int, default=64, help="candidate rows per block")
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / "data" / args.dataset / "states.npy"
    states = np.load(path, allow_pickle=False)
    selected = select_seeds(states, args.k, args.seed, args.batch_size)
    print(" ".join(map(str, selected)))


if __name__ == "__main__":
    main()
