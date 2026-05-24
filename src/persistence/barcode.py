"""
Barcode extraction for finite persistence modules sampled on a fixed grid.

The modules in this repository are finite diagrams

    V_0 -> V_1 -> ... -> V_{T-1}

of finite-dimensional vector spaces over F_2.  This file extracts the interval
multiplicities of such a representation using the rank invariant.  Intervals
are reported with inclusive index endpoints [birth_index, death_index].  For
conventional barcode plotting, an interval ending at index j < T - 1 has death
value epsilons[j + 1], while an interval alive at the final sampled scale is
reported with death = +infinity by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from src.algebra import f2
from src.persistence.module import PersistenceModule


@dataclass(frozen=True)
class BarcodeInterval:
    """
    One interval summand in a finite-grid persistence module.

    birth_index/death_index are inclusive indices in the sampled epsilon grid.
    death is the first epsilon value at which the class is no longer present;
    if the class is still alive at the last sampled scale, death is np.inf by
    default and essential=True.
    """

    dim: int
    birth_index: int
    death_index: int
    birth: float
    death: float
    multiplicity: int = 1
    essential: bool = False
    metadata: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "dim": int(self.dim),
            "birth_index": int(self.birth_index),
            "death_index": int(self.death_index),
            "birth": float(self.birth),
            "death": float(self.death),
            "multiplicity": int(self.multiplicity),
            "essential": bool(self.essential),
            **({} if self.metadata is None else self.metadata),
        }


@dataclass
class BarcodeResult:
    """
    Barcode decomposition of one finite-grid persistence module.
    """

    module: PersistenceModule
    intervals: list[BarcodeInterval]
    rank_invariant: np.ndarray
    metadata: dict[str, Any] | None = None

    def expanded_intervals(self) -> list[BarcodeInterval]:
        """Return one interval per multiplicity count."""
        out: list[BarcodeInterval] = []
        for interval in self.intervals:
            for _ in range(int(interval.multiplicity)):
                out.append(
                    BarcodeInterval(
                        dim=interval.dim,
                        birth_index=interval.birth_index,
                        death_index=interval.death_index,
                        birth=interval.birth,
                        death=interval.death,
                        multiplicity=1,
                        essential=interval.essential,
                        metadata=interval.metadata,
                    )
                )
        return out

    def total_multiplicity(self) -> int:
        return int(sum(interval.multiplicity for interval in self.intervals))

    def to_rows(self, *, expand: bool = False) -> list[dict[str, Any]]:
        items: Iterable[BarcodeInterval]
        items = self.expanded_intervals() if expand else self.intervals
        return [interval.as_dict() for interval in items]

    def betti_curve_from_intervals(self) -> np.ndarray:
        dims = np.zeros(self.module.num_scales, dtype=int)
        for interval in self.intervals:
            dims[interval.birth_index: interval.death_index + 1] += int(interval.multiplicity)
        return dims

    def check_reconstructs_betti(self) -> bool:
        return np.array_equal(
            self.betti_curve_from_intervals(),
            self.module.vector_dims,
        )


def _composition_matrix(module: PersistenceModule, i: int, j: int) -> np.ndarray:
    """
    Matrix for V_i -> V_j, with i <= j.
    """
    if i < 0 or j < i or j >= module.num_scales:
        raise ValueError(f"Invalid composition indices i={i}, j={j}.")

    source_dim = int(module.vector_dims[i])
    target_dim = int(module.vector_dims[j])

    if i == j:
        return np.eye(source_dim, dtype=np.uint8)

    if source_dim == 0 or target_dim == 0:
        return np.zeros((target_dim, source_dim), dtype=np.uint8)

    comp = np.eye(source_dim, dtype=np.uint8)
    for t in range(i, j):
        comp = f2.as_uint8_mod2(module.structure_map(t) @ comp)

    return comp


def rank_invariant(module: PersistenceModule) -> np.ndarray:
    """
    Return rho[i, j] = rank(V_i -> V_j) for i <= j, and zero for i > j.
    """
    n = module.num_scales
    rho = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(i, n):
            if i == j:
                rho[i, j] = int(module.vector_dims[i])
            else:
                rho[i, j] = f2.rank(_composition_matrix(module, i, j))

    return rho


def barcode_from_module(
    module: PersistenceModule,
    *,
    infinite_death: float = np.inf,
    metadata: dict[str, Any] | None = None,
) -> BarcodeResult:
    """
    Decompose a finite-grid persistence module into interval multiplicities.

    For intervals with inclusive endpoint death_index < T - 1, the reported
    death value is epsilons[death_index + 1], i.e. the first sampled scale at
    which the interval is no longer alive.  Intervals alive at T - 1 are marked
    essential and assigned death=infinite_death.
    """
    n = module.num_scales
    eps = np.asarray(module.epsilons, dtype=float)
    rho = rank_invariant(module)

    def r(i: int, j: int) -> int:
        if i < 0 or j >= n or i > j:
            return 0
        return int(rho[i, j])

    intervals: list[BarcodeInterval] = []

    for birth_index in range(n):
        for death_index in range(birth_index, n):
            multiplicity = (
                r(birth_index, death_index)
                - r(birth_index - 1, death_index)
                - r(birth_index, death_index + 1)
                + r(birth_index - 1, death_index + 1)
            )

            if multiplicity < 0:
                raise ValueError(
                    "Negative interval multiplicity while decomposing module: "
                    f"birth_index={birth_index}, death_index={death_index}, "
                    f"multiplicity={multiplicity}. This usually indicates an "
                    "invalid persistence module or noncommuting structure maps."
                )

            if multiplicity == 0:
                continue

            essential = death_index == n - 1
            death = float(infinite_death) if essential else float(eps[death_index + 1])

            intervals.append(
                BarcodeInterval(
                    dim=int(module.dim),
                    birth_index=int(birth_index),
                    death_index=int(death_index),
                    birth=float(eps[birth_index]),
                    death=death,
                    multiplicity=int(multiplicity),
                    essential=essential,
                    metadata={} if metadata is None else dict(metadata),
                )
            )

    result = BarcodeResult(
        module=module,
        intervals=intervals,
        rank_invariant=rho,
        metadata={} if metadata is None else metadata,
    )

    if not result.check_reconstructs_betti():
        raise ValueError(
            "Barcode decomposition failed to reconstruct the module beta curve."
        )

    return result
