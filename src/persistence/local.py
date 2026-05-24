"""
Given a fixed local point subset and epsilon schedule:
  build Rips complexes across scales
  compute homology bases across scales
  compute scale maps across scales
  return PersistenceModule for each homology dimension

Reusable finite persistence computation on a point cloud or point-cloud view.

This module builds persistence modules directly from Rips complexes over an
epsilon schedule:

    Rips_eps0(X) -> Rips_eps1(X) -> ... -> Rips_epsm(X)

For each homology dimension k, it computes:

    H_k(Rips_eps0(X)) -> H_k(Rips_eps1(X)) -> ... -> H_k(Rips_epsm(X))

This is the shared engine for:
    - direct/global persistence
    - local persistence on cover pieces
    - local persistence on cover overlaps

It does not know about Mayer-Vietoris assembly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict

import numpy as np

from src.complexes.rips import RipsComplex, build_rips_complex
from src.complexes.boundary import (
    BoundaryMatrices,
    build_boundary_matrices,
    check_chain_complex,
)
from src.complexes.homology_basis import HomologyBasis, compute_homology_basis
from src.maps.scale_inclusion import (
    build_scale_inclusion_map,
    induced_scale_homology_map,
)
from src.persistence.module import PersistenceModule

try:
    from src.scheduler.epsilon_schedule import EpsilonSchedule
except ImportError:
    from src.experiments.epsilon_schedule import EpsilonSchedule


class HomologyFromBases:
    """
    Lightweight homology result used when homology bases have already been
    computed.

    This avoids running compute_homology(...) and compute_homology_basis(...)
    separately, which duplicates GF(2) linear algebra.
    """

    def __init__(self, betti_by_dim: dict[int, int]):
        self.betti_by_dim = {
            int(k): int(v)
            for k, v in betti_by_dim.items()
        }

    def beta(self, k: int) -> int:
        """

        :param k: index int
        :return: Betti number at a dimension
        """
        return self.betti_by_dim.get(int(k), 0)

@dataclass
class PersistenceScaleData:
    """
    Data computed at one epsilon value.

    This stores enough information to build scale-induced homology maps between
    adjacent epsilon values.
    """

    epsilon: float
    rips: RipsComplex
    boundaries: BoundaryMatrices
    homology: HomologyFromBases
    bases: Dict[int, HomologyBasis]

    wall_time_rips: float
    wall_time_boundary: float
    wall_time_homology: float
    wall_time_total: float

    def beta(self, k: int) -> int:
        """

        :param k: index int
        :return: Betti number at a dimension
        """
        return self.homology.beta(k)


@dataclass
class PersistenceComputationResult:
    """
    Persistence computation result for one cloud or view.

    modules[k] is the finite persistence module for H_k.
    """

    cloud: object
    schedule: EpsilonSchedule
    max_homology_dim: int

    scale_data: list[PersistenceScaleData]
    modules: Dict[int, PersistenceModule]

    wall_time_scales: float
    wall_time_maps: float
    wall_time_total: float

    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def epsilons(self) -> np.ndarray:
        """

        :return: array of all scheduled epsilon values
        """
        return self.schedule.epsilons

    def module(self, k: int) -> PersistenceModule:
        """

        :param k: index
        :return: fetched PersistenceModule object
        """
        return self.modules[k]

    def beta_curve(self, k: int) -> np.ndarray:
        """

        :param k: index
        :return: beta curve at index
        """
        return self.modules[k].beta_curve()

    def rank_curve(self, k: int) -> np.ndarray:
        """

        :param k: index
        :return: rank curve at index
        """
        return self.modules[k].rank_curve()

    def summary(self) -> str:
        """

        :return: summary string for logging
        """
        parts = [
            "PersistenceComputationResult(",
            f"num_scales={len(self.epsilons)}",
            f"eps_min={float(self.epsilons[0]):.6g}",
            f"eps_max={float(self.epsilons[-1]):.6g}",
            f"max_homology_dim={self.max_homology_dim}",
        ]

        if hasattr(self.cloud, "n"):
            parts.append(f"n={self.cloud.n}")

        if hasattr(self.cloud, "d"):
            parts.append(f"d={self.cloud.d}")

        for k in range(self.max_homology_dim + 1):
            parts.append(f"beta_{k}={self.beta_curve(k).tolist()}")

        parts.append(f"wall_time_total={self.wall_time_total:.4f}s")
        parts.append(")")

        return ", ".join(parts)


def compute_persistence_scale_data(
    cloud,
    *,
    epsilon: float,
    max_homology_dim: int,
) -> PersistenceScaleData:
    """
    Compute Rips, boundaries, homology, and homology bases at one scale.

    We build the Rips complex one dimension above max_homology_dim because
    H_k requires the boundary d_{k+1}.
    """
    total_start = perf_counter()

    rips_start = perf_counter()
    rips = build_rips_complex(
        cloud,
        epsilon=float(epsilon),
        max_dim=max_homology_dim + 1,
    )
    wall_time_rips = perf_counter() - rips_start

    boundary_start = perf_counter()
    boundaries = build_boundary_matrices(rips)
    wall_time_boundary = perf_counter() - boundary_start

    if not check_chain_complex(boundaries):
        raise ValueError(f"Boundary matrices failed d d = 0 at epsilon={epsilon}.")

    homology_start = perf_counter()

    bases = {
        k: compute_homology_basis(boundaries, k)
        for k in range(max_homology_dim + 1)
    }

    # homology = compute_homology(
    #     rips,
    #     boundaries,
    #     max_dim=max_homology_dim,
    # )
    homology = HomologyFromBases(
        betti_by_dim = {
            k: bases[k].betti
            for k in range(max_homology_dim + 1)
        }
    )

    wall_time_homology = perf_counter() - homology_start
    wall_time_total = perf_counter() - total_start

    return PersistenceScaleData(
        epsilon=float(epsilon),
        rips=rips,
        boundaries=boundaries,
        homology=homology,
        bases=bases,
        wall_time_rips=wall_time_rips,
        wall_time_boundary=wall_time_boundary,
        wall_time_homology=wall_time_homology,
        wall_time_total=wall_time_total,
    )


def build_persistence_modules_from_scale_data(
    scale_data: list[PersistenceScaleData],
    *,
    max_homology_dim: int,
    metadata: Dict[str, Any] | None = None,
) -> Dict[int, PersistenceModule]:
    """
    Build one PersistenceModule for each homology dimension.

    The vector spaces are H_k at each epsilon.
    The structure maps are induced by scale inclusions between adjacent Rips
    complexes.
    """
    if len(scale_data) == 0:
        raise ValueError("Need at least one scale.")

    epsilons = np.asarray(
        [item.epsilon for item in scale_data],
        dtype=float,
    )

    if np.any(np.diff(epsilons) < 0):
        raise ValueError("scale_data must be sorted by increasing epsilon.")

    modules: Dict[int, PersistenceModule] = {}

    for k in range(max_homology_dim + 1):
        vector_dims = np.asarray(
            [item.bases[k].betti for item in scale_data],
            dtype=int,
        )

        maps = []

        for i in range(len(scale_data) - 1):
            source_data = scale_data[i]
            target_data = scale_data[i + 1]

            scale_inclusion = build_scale_inclusion_map(
                source_rips=source_data.rips,
                target_rips=target_data.rips,
                strict=True,
                require_same_vertices=True,
            )

            hmap = induced_scale_homology_map(
                scale_inclusion,
                source_basis=source_data.bases[k],
                target_basis=target_data.bases[k],
            )

            maps.append(hmap.matrix)

        modules[k] = PersistenceModule(
            dim=k,
            epsilons=epsilons,
            vector_dims=vector_dims,
            maps=maps,
            metadata={} if metadata is None else metadata,
        )

    return modules


def run_persistence(
    cloud,
    *,
    schedule: EpsilonSchedule,
    max_homology_dim: int = 1,
    metadata: Dict[str, Any] | None = None,
) -> PersistenceComputationResult:
    """
    Compute finite persistence modules for one point cloud or point-cloud view.

    Args:
        cloud:
            PointCloud or PointCloudView.

        schedule:
            EpsilonSchedule.

        max_homology_dim:
            Compute H_0 through H_max.

        metadata:
            Optional diagnostic metadata.

    Returns:
        PersistenceComputationResult.
    """
    if max_homology_dim < 0:
        raise ValueError("max_homology_dim must be nonnegative.")

    total_start = perf_counter()

    scale_start = perf_counter()
    scale_data = [
        compute_persistence_scale_data(
            cloud,
            epsilon=float(eps),
            max_homology_dim=max_homology_dim,
        )
        for eps in schedule.epsilons
    ]
    wall_time_scales = perf_counter() - scale_start

    map_start = perf_counter()
    modules = build_persistence_modules_from_scale_data(
        scale_data,
        max_homology_dim=max_homology_dim,
        metadata=metadata,
    )
    wall_time_maps = perf_counter() - map_start

    wall_time_total = perf_counter() - total_start

    return PersistenceComputationResult(
        cloud=cloud,
        schedule=schedule,
        max_homology_dim=max_homology_dim,
        scale_data=scale_data,
        modules=modules,
        wall_time_scales=wall_time_scales,
        wall_time_maps=wall_time_maps,
        wall_time_total=wall_time_total,
        metadata={} if metadata is None else metadata,
    )
