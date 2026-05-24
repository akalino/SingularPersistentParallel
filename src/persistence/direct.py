"""
Direct will build direct GLOBAL persistence module.
This is meant to be a baseline and sanity check.
Computation comes directly from the big Rips complexes,
and has no MV decomposition.

Direct finite persistence modules from global Rips complexes.

This module builds persistence modules directly, without Mayer-Vietoris
decomposition.

Given epsilons

    eps_0 <= eps_1 <= ... <= eps_m

we build global Rips complexes

    Rips_{eps_0}(X), Rips_{eps_1}(X), ..., Rips_{eps_m}(X)

compute homology bases at each scale, and compute scale-induced maps

    H_k(Rips_{eps_i}(X)) -> H_k(Rips_{eps_{i+1}}(X)).

The output is a PersistenceModule:

    V_0 -> V_1 -> ... -> V_m

where V_i = H_k(Rips_{eps_i}(X)).

This is the direct/global baseline. It is useful for validating Betti curves,
scale maps, and later Mayer-Vietoris persistence-module assembly.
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
from src.complexes.homology import HomologyResult, compute_homology
from src.complexes.homology_basis import HomologyBasis, compute_homology_basis
from src.data.pointcloud import PointCloud
from src.maps.scale_inclusion import (
    build_scale_inclusion_map,
    induced_scale_homology_map,
)
from src.persistence.module import PersistenceModule
from src.scheduler.epsilon_schedule import EpsilonSchedule, schedule_from_values


@dataclass
class DirectScaleData:
    """
    Data computed at a single epsilon scale.
    """

    epsilon: float
    rips: RipsComplex
    boundaries: BoundaryMatrices
    homology: HomologyResult
    bases: Dict[int, HomologyBasis]
    wall_time_rips: float
    wall_time_boundary: float
    wall_time_homology: float
    wall_time_total: float


@dataclass
class DirectPersistenceResult:
    """
    Direct global persistence computation result.

    modules[k] is the finite persistence module for H_k.
    """

    cloud: PointCloud
    schedule: EpsilonSchedule
    max_homology_dim: int
    scale_data: list[DirectScaleData]
    modules: Dict[int, PersistenceModule]
    wall_time_scales: float
    wall_time_maps: float
    wall_time_total: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def epsilons(self) -> np.ndarray:
        return self.schedule.epsilons

    def module(self, k: int) -> PersistenceModule:
        return self.modules[k]

    def beta_curve(self, k: int) -> np.ndarray:
        return self.modules[k].beta_curve()

    def rank_curve(self, k: int) -> np.ndarray:
        return self.modules[k].rank_curve()

    def summary(self) -> str:
        parts = [
            "DirectPersistenceResult(",
            f"n={self.cloud.n}",
            f"d={self.cloud.d}",
            f"num_scales={len(self.epsilons)}",
            f"eps_min={float(self.epsilons[0]):.6g}",
            f"eps_max={float(self.epsilons[-1]):.6g}",
            f"max_homology_dim={self.max_homology_dim}",
        ]

        for k in range(self.max_homology_dim + 1):
            parts.append(f"beta_{k}={self.beta_curve(k).tolist()}")

        parts.append(f"wall_time_total={self.wall_time_total:.4f}s")
        parts.append(")")

        return ", ".join(parts)


def compute_scale_data(
    cloud: PointCloud,
    *,
    epsilon: float,
    max_homology_dim: int,
) -> DirectScaleData:
    """
    Compute global Rips, boundaries, homology, and homology bases at one scale.

    We build the Rips complex one dimension above max_homology_dim because
    beta_k and H_k representatives require d_{k+1}.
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

    homology = compute_homology(
        rips,
        boundaries,
        max_dim=max_homology_dim,
    )

    bases = {
        k: compute_homology_basis(boundaries, k)
        for k in range(max_homology_dim + 1)
    }

    wall_time_homology = perf_counter() - homology_start
    wall_time_total = perf_counter() - total_start

    return DirectScaleData(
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


def build_direct_persistence_modules(
    scale_data: list[DirectScaleData],
    *,
    max_homology_dim: int,
) -> Dict[int, PersistenceModule]:
    """
    Build one PersistenceModule for each homology dimension.

    The vector spaces come from homology bases at each scale.
    The structure maps come from scale-induced homology maps between adjacent
    Rips complexes.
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
            metadata={
                "source": "direct_global_rips",
            },
        )

    return modules


def run_direct_persistence(
    cloud: PointCloud,
    *,
    schedule: EpsilonSchedule,
    max_homology_dim: int = 1,
) -> DirectPersistenceResult:
    """
    Build direct global finite persistence modules for H_0 through H_max.

    Args:
        cloud:
            Input point cloud.

        schedule:
            EpsilonSchedule.

        max_homology_dim:
            Maximum homology dimension to compute.

    Returns:
        DirectPersistenceResult containing modules and per-scale data.
    """
    if max_homology_dim < 0:
        raise ValueError("max_homology_dim must be nonnegative.")

    total_start = perf_counter()

    scale_start = perf_counter()
    scale_data = [
        compute_scale_data(
            cloud,
            epsilon=float(eps),
            max_homology_dim=max_homology_dim,
        )
        for eps in schedule.epsilons
    ]
    wall_time_scales = perf_counter() - scale_start

    map_start = perf_counter()
    modules = build_direct_persistence_modules(
        scale_data,
        max_homology_dim=max_homology_dim,
    )
    wall_time_maps = perf_counter() - map_start

    wall_time_total = perf_counter() - total_start

    return DirectPersistenceResult(
        cloud=cloud,
        schedule=schedule,
        max_homology_dim=max_homology_dim,
        scale_data=scale_data,
        modules=modules,
        wall_time_scales=wall_time_scales,
        wall_time_maps=wall_time_maps,
        wall_time_total=wall_time_total,
        metadata={
            "source": "direct_global_rips",
        },
    )


def direct_modules_from_betti_curve_scales(
    cloud: PointCloud,
    *,
    epsilons: np.ndarray,
    max_homology_dim: int = 1,
) -> DirectPersistenceResult:
    """
    Convenience wrapper when you have raw epsilon values rather than an
    EpsilonSchedule.
    """
    schedule = schedule_from_values(epsilons)
    return run_direct_persistence(
        cloud,
        schedule=schedule,
        max_homology_dim=max_homology_dim,
    )
