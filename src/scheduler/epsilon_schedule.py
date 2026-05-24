"""
Utilities for constructing epsilon schedules.

These schedules are meant to bridge fixed-scale experiments and multi-scale
Betti-curve experiments.

The functions here do not compute homology. They only choose candidate Rips
scales from k-nearest-neighbor distances or from manually supplied ranges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors


N_JOBS = 16

@dataclass
class EpsilonSchedule:
    """
    container for epsilon scale values for Rips
    """
    epsilons: np.ndarray
    source: str
    metadata: dict

    def __post_init__(self):
        self.epsilons = np.asarray(self.epsilons, dtype=float)

        if self.epsilons.ndim != 1:
            raise ValueError("epsilons must be a one-dimensional array.")

        if len(self.epsilons) == 0:
            raise ValueError("epsilon schedule cannot be empty.")

        if np.any(~np.isfinite(self.epsilons)):
            raise ValueError("epsilon schedule contains non-finite values.")

        if np.any(self.epsilons < 0):
            raise ValueError("epsilon schedule contains negative values.")

        self.epsilons = np.unique(np.sort(self.epsilons))

    def __len__(self) -> int:
        return len(self.epsilons)

    def __iter__(self):
        return iter(self.epsilons)

    @property
    def min(self) -> float:
        return float(self.epsilons[0])

    @property
    def max(self) -> float:
        return float(self.epsilons[-1])

    def as_list(self) -> list[float]:
        return [float(x) for x in self.epsilons]

    def summary(self) -> str:
        return (
            f"EpsilonSchedule(source={self.source!r}, "
            f"num={len(self)}, min={self.min:.6g}, max={self.max:.6g})"
        )


def kth_neighbor_distances(
    x: np.ndarray,
    k: int,
    *,
    metric: str = "euclidean",
) -> np.ndarray:
    """
    Return distance from each point to its k-th nearest neighbor, excluding self.

    :param x: point cloud of shape
    :param k: neighbor index
    :param metric: metric passed to NearestNeighbors
    """
    x = np.asarray(x, dtype=float)

    if x.ndim != 2:
        raise ValueError(f"X must have shape (n, d), got {x.shape}.")

    if k <= 0:
        raise ValueError("k must be positive.")

    if x.shape[0] <= k:
        raise ValueError(f"Need n > k. Got n={x.shape[0]}, k={k}.")

    n_brs = NearestNeighbors(
        n_neighbors=k + 1,
        metric=metric,
        n_jobs=N_JOBS
    )
    n_brs.fit(x)
    distances, _ = n_brs.kneighbors(x)

    return distances[:, k]


def schedule_from_knn_quantiles(
    x: np.ndarray,
    *,
    k_values: Sequence[int] = (4, 8, 16),
    quantiles: Sequence[float] = (0.25, 0.5, 0.75, 0.9),
    metric: str = "euclidean",
    include_zero: bool = False,
) -> EpsilonSchedule:
    """
    Construct epsilon candidates from kNN-distance quantiles.
    """
    if len(k_values) == 0:
        raise ValueError("k_values cannot be empty.")

    if len(quantiles) == 0:
        raise ValueError("quantiles cannot be empty.")

    values = []
    metadata = {
        "k_values": [int(k) for k in k_values],
        "quantiles": [float(q) for q in quantiles],
        "metric": metric,
        "entries": [],
    }

    for q in quantiles:
        if q < 0 or q > 1:
            raise ValueError(f"Quantile must be in [0, 1], got {q}.")

    for k in k_values:
        kth = kth_neighbor_distances(x, int(k), metric=metric)

        for q in quantiles:
            eps = float(np.quantile(kth, q))
            values.append(eps)
            metadata["entries"].append(
                {
                    "k": int(k),
                    "quantile": float(q),
                    "epsilon": eps,
                }
            )

    if include_zero:
        values.append(0.0)

    return EpsilonSchedule(
        epsilons=np.asarray(values, dtype=float),
        source="knn_quantiles",
        metadata=metadata,
    )


def schedule_from_knn_range(
    x: np.ndarray,
    *,
    k_min: int = 4,
    q_min: float = 0.25,
    k_max: int = 16,
    q_max: float = 0.9,
    num: int = 20,
    metric: str = "euclidean",
    spacing: str = "linear",
    include_zero: bool = False,
) -> EpsilonSchedule:
    """
    Construct a dense epsilon schedule from a kNN-derived range.

    The lower endpoint is quantile q_min of k_min-neighbor distances.
    The upper endpoint is quantile q_max of k_max-neighbor distances.
    """
    if num <= 0:
        raise ValueError("num must be positive.")

    d_min = kth_neighbor_distances(x, int(k_min), metric=metric)
    d_max = kth_neighbor_distances(x, int(k_max), metric=metric)

    eps_min = float(np.quantile(d_min, q_min))
    eps_max = float(np.quantile(d_max, q_max))
    print(f"[SCHEDULER] kNN eps_min: {eps_min}, eps_max: {eps_max}")


    if eps_min > eps_max:
        eps_min, eps_max = eps_max, eps_min

    if spacing == "linear":
        eps = np.linspace(eps_min, eps_max, num=num)
    elif spacing == "log":
        if eps_min <= 0:
            raise ValueError("log spacing requires eps_min > 0.")
        eps = np.geomspace(eps_min, eps_max, num=num)
    else:
        raise ValueError(f"Unknown spacing {spacing!r}; expected 'linear' or 'log'.")

    if include_zero:
        eps = np.concatenate([[0.0], eps])

    return EpsilonSchedule(
        epsilons=eps,
        source="knn_range",
        metadata={
            "k_min": int(k_min),
            "q_min": float(q_min),
            "k_max": int(k_max),
            "q_max": float(q_max),
            "num": int(num),
            "metric": metric,
            "spacing": spacing,
            "eps_min": eps_min,
            "eps_max": eps_max,
        },
    )


def schedule_from_manual_range(
    eps_min: float,
    eps_max: float,
    *,
    num: int = 20,
    spacing: str = "linear",
    include_zero: bool = False,
) -> EpsilonSchedule:
    """
    Construct an epsilon schedule from a manually supplied range.
    """
    if eps_min < 0 or eps_max < 0:
        raise ValueError("eps_min and eps_max must be nonnegative.")

    if eps_min > eps_max:
        eps_min, eps_max = eps_max, eps_min

    if num <= 0:
        raise ValueError("num must be positive.")

    if spacing == "linear":
        eps = np.linspace(eps_min, eps_max, num=num)
    elif spacing == "log":
        if eps_min <= 0:
            raise ValueError("log spacing requires eps_min > 0.")
        eps = np.geomspace(eps_min, eps_max, num=num)
    else:
        raise ValueError(f"Unknown spacing {spacing!r}; expected 'linear' or 'log'.")

    if include_zero:
        eps = np.concatenate([[0.0], eps])

    return EpsilonSchedule(
        epsilons=eps,
        source="manual_range",
        metadata={
            "eps_min": float(eps_min),
            "eps_max": float(eps_max),
            "num": int(num),
            "spacing": spacing,
        },
    )


def schedule_from_values(
    values: Iterable[float],
    *,
    include_zero: bool = False,
    source: str = "manual_values",
) -> EpsilonSchedule:
    """
    Construct an epsilon schedule from explicit values.
    """
    eps = [float(v) for v in values]

    if include_zero:
        eps.append(0.0)

    return EpsilonSchedule(
        epsilons=np.asarray(eps, dtype=float),
        source=source,
        metadata={"values": eps},
    )


def width_for_epsilon(
    epsilon: float,
    *,
    width_multiplier: float = 4.0,
) -> float:
    """
    Convert epsilon to interval-cover width.

    For the current 1D path-nerve Mayer-Vietoris assembly, use
    width_multiplier > 2.
    """
    if width_multiplier <= 2.0:
        raise ValueError(
            "width_multiplier must be > 2.0 for the current path-nerve assembly."
        )

    return float(width_multiplier * epsilon)


def widths_for_schedule(
    schedule: EpsilonSchedule,
    *,
    width_multiplier: float = 4.0,
) -> np.ndarray:
    """
    Return interval widths corresponding to each epsilon in a schedule.
    """
    return np.asarray(
        [
            width_for_epsilon(eps, width_multiplier=width_multiplier)
            for eps in schedule.epsilons
        ],
        dtype=float,
    )
