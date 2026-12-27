"""Paired bootstrap confidence intervals and exact McNemar hypothesis testing."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binomtest


@dataclass
class PairedComparisonResult:
    n_pairs: int
    mean_a: float
    mean_b: float
    delta_b_minus_a: float
    ci95_low: float
    ci95_high: float
    bootstrap_p_two_sided: float
    mcnemar_exact_p: float | None = None
    b_wins: int | None = None
    a_wins: int | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def paired_bootstrap_ci(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 12345,
) -> PairedComparisonResult:
    """Compute paired 95% bootstrap CI and two-sided p-value for (B - A)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D arrays of equal length.")

    diffs = b - a
    obs_delta = float(diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided sign/bootstrap p-value around 0
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))

    # If binary {0, 1}, also compute exact two-sided McNemar test
    is_binary = bool(np.all((a == 0.0) | (a == 1.0)) and np.all((b == 0.0) | (b == 1.0)))
    mcnemar_p: float | None = None
    b_wins: int | None = None
    a_wins: int | None = None
    if is_binary:
        b_wins = int(np.sum((a == 0.0) & (b == 1.0)))
        a_wins = int(np.sum((a == 1.0) & (b == 0.0)))
        discordant = b_wins + a_wins
        mcnemar_p = 1.0 if discordant == 0 else float(binomtest(b_wins, discordant, 0.5).pvalue)

    return PairedComparisonResult(
        n_pairs=len(a),
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta_b_minus_a=obs_delta,
        ci95_low=float(ci_low),
        ci95_high=float(ci_high),
        bootstrap_p_two_sided=p_two_sided,
        mcnemar_exact_p=mcnemar_p,
        b_wins=b_wins,
        a_wins=a_wins,
    )
