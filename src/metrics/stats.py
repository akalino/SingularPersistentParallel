"""
Measurements of runtime/memory per complex size.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Dict, Optional

import os
import psutil

import numpy as np


@dataclass
class Timer:
    """
    container for time tracking
    """
    start_time: float
    end_time: Optional[float] = None

    @classmethod
    def start(cls) -> "Timer":
        """

        :return: start of timer
        """
        return cls(start_time=perf_counter())

    def stop(self) -> float:
        """

        :return: stop of timer
        """
        self.end_time = perf_counter()
        return self.elapsed

    @property
    def elapsed(self) -> float:
        """

        :return: elapsed time
        """
        end = perf_counter() if self.end_time is None else self.end_time
        return end - self.start_time


def current_memory_mb() -> Optional[float]:
    """

    :return: memory measurement
    """
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024.0**2)


@dataclass
class RipsStats:
    """
    Size statistics for a local Rips complex.
    """

    num_points: int
    simplices_by_dim: Dict[int, int]
    total_simplices: int
    max_dim_present: int

    @classmethod
    def from_rips(cls, rips) -> "RipsStats":
        """

        :param rips: Rips object(s)
        :return: class of metrics for Rips
        """
        simplices_by_dim = {
            int(dim): int(len(simplices))
            for dim, simplices in rips.simplices.items()
        }

        total = int(sum(simplices_by_dim.values()))

        nonzero_dims = [
            dim for dim, count in simplices_by_dim.items()
            if count > 0
        ]
        max_dim_present = max(nonzero_dims) if nonzero_dims else -1

        return cls(
            num_points=int(rips.cloud.n),
            simplices_by_dim=simplices_by_dim,
            total_simplices=total,
            max_dim_present=int(max_dim_present),
        )


@dataclass
class BoundaryStats:
    """
    Size statistics for boundary matrices.
    """

    matrix_shapes: Dict[int, tuple[int, int]]
    nnz_by_dim: Dict[int, int]
    total_nnz: int

    @classmethod
    def from_boundaries(cls, boundaries) -> "BoundaryStats":
        """
        stats for boundary computations
        :param boundaries: boundary matrices
        :return: boundary stats object
        """
        matrix_shapes = {}
        nnz_by_dim = {}

        for k, matrix in boundaries.boundary.items():
            matrix_shapes[int(k)] = tuple(int(x) for x in matrix.shape)
            nnz_by_dim[int(k)] = int(matrix.nnz)

        return cls(
            matrix_shapes=matrix_shapes,
            nnz_by_dim=nnz_by_dim,
            total_nnz=int(sum(nnz_by_dim.values())),
        )


@dataclass
class HomologyStats:
    """
    Homology dimensions and basis sizes for a local computation.
    """

    betti: Dict[int, int]
    cycle_dim: Dict[int, int]
    boundary_dim: Dict[int, int]
    chain_dim: Dict[int, int]
    basis_betti: Dict[int, int] = field(default_factory=dict)

    @classmethod
    def from_homology(cls, homology, bases=None) -> "HomologyStats":
        """

        :param homology: input per/post homology object
        :param bases: the associated basis matrices
        :return: stats object
        """
        basis_betti = {}

        if bases is not None:
            basis_betti = {
                int(k): int(basis.betti)
                for k, basis in bases.items()
            }

        return cls(
            betti={int(k): int(v) for k, v in homology.betti.items()},
            cycle_dim={int(k): int(v) for k, v in homology.cycle_dim.items()},
            boundary_dim={int(k): int(v) for k, v in homology.boundary_dim.items()},
            chain_dim={int(k): int(v) for k, v in homology.chain_dim.items()},
            basis_betti=basis_betti,
        )


@dataclass
class LocalComputationStats:
    """
    Combined stats for one local task.
    """

    task_id: str
    kind: str
    num_input_points: int

    rips: RipsStats
    boundaries: BoundaryStats
    homology: HomologyStats

    wall_time_total: Optional[float] = None
    wall_time_rips: Optional[float] = None
    wall_time_boundary: Optional[float] = None
    wall_time_homology: Optional[float] = None

    memory_before_mb: Optional[float] = None
    memory_after_mb: Optional[float] = None

    basis_times_by_dim: dict[int, float] | None = None

    @property
    def memory_delta_mb(self) -> Optional[float]:
        """

        :return: all memory pre and post steps
        """
        if self.memory_before_mb is None or self.memory_after_mb is None:
            return None
        return self.memory_after_mb - self.memory_before_mb


@dataclass
class CoverStats:
    """
    Basic size statistics for pieces and overlaps.
    """

    num_pieces: int
    num_overlaps: int

    piece_sizes: list[int]
    overlap_sizes: list[int]

    min_piece_size: int
    max_piece_size: int
    mean_piece_size: float

    min_overlap_size: int
    max_overlap_size: int
    mean_overlap_size: float

    @classmethod
    def from_cover(
        cls,
        pieces: list[np.ndarray],
        overlaps: list[np.ndarray],
    ) -> "CoverStats":
        piece_sizes = [int(len(p)) for p in pieces]
        overlap_sizes = [int(len(o)) for o in overlaps]

        def min_or_zero(xs: list[int]) -> int:
            return min(xs) if xs else 0

        def max_or_zero(xs: list[int]) -> int:
            return max(xs) if xs else 0

        def mean_or_zero(xs: list[int]) -> float:
            return float(np.mean(xs)) if xs else 0.0

        return cls(
            num_pieces=len(pieces),
            num_overlaps=len(overlaps),
            piece_sizes=piece_sizes,
            overlap_sizes=overlap_sizes,
            min_piece_size=min_or_zero(piece_sizes),
            max_piece_size=max_or_zero(piece_sizes),
            mean_piece_size=mean_or_zero(piece_sizes),
            min_overlap_size=min_or_zero(overlap_sizes),
            max_overlap_size=max_or_zero(overlap_sizes),
            mean_overlap_size=mean_or_zero(overlap_sizes),
        )


def summarize_local_results(local_results: Dict[str, object]) -> Dict[str, float | int]:
    """
    Aggregate a dictionary of LocalResult objects.

    This assumes LocalResult has a .stats attribute. If not, it falls back to
    inspecting .rips when available.

    The sum_* timing fields are sums across tasks, not wall-clock time. In a
    parallel run, these can exceed the observed wall-clock local time.
    """
    num_tasks = len(local_results)

    total_simplices = 0
    max_simplices = 0
    max_points = 0
    total_boundary_nnz = 0

    sum_local_wall_time = 0.0
    sum_local_rips_time = 0.0
    sum_local_boundary_time = 0.0
    sum_local_homology_time = 0.0

    max_local_wall_time = 0.0
    max_local_rips_time = 0.0
    max_local_boundary_time = 0.0
    max_local_homology_time = 0.0

    num_piece_tasks = 0
    num_overlap_tasks = 0

    total_piece_points = 0
    total_overlap_points = 0
    max_piece_points = 0
    max_overlap_points = 0

    total_piece_simplices = 0
    total_overlap_simplices = 0
    max_piece_simplices = 0
    max_overlap_simplices = 0

    sum_basis_time_dim_0 = 0.0
    sum_basis_time_dim_1 = 0.0
    sum_basis_time_dim_2 = 0.0

    max_basis_time_dim_0 = 0.0
    max_basis_time_dim_1 = 0.0
    max_basis_time_dim_2 = 0.0

    for result in local_results.values():
        stats = getattr(result, "stats", None)

        if stats is not None:
            kind = stats.kind
            points = int(stats.rips.num_points)
            simplices = int(stats.rips.total_simplices)

            total_simplices += simplices
            max_simplices = max(max_simplices, simplices)
            max_points = max(max_points, points)
            total_boundary_nnz += int(stats.boundaries.total_nnz)

            if stats.basis_times_by_dim is not None:
                for dim, value in stats.basis_times_by_dim.items():
                    dim = int(dim)
                    value = float(value)

                    if dim == 0:
                        sum_basis_time_dim_0 += value
                        max_basis_time_dim_0 = max(max_basis_time_dim_0, value)
                    elif dim == 1:
                        sum_basis_time_dim_1 += value
                        max_basis_time_dim_1 = max(max_basis_time_dim_1, value)
                    elif dim == 2:
                        sum_basis_time_dim_2 += value
                        max_basis_time_dim_2 = max(max_basis_time_dim_2, value)

            if kind == "piece":
                num_piece_tasks += 1
                total_piece_points += points
                max_piece_points = max(max_piece_points, points)
                total_piece_simplices += simplices
                max_piece_simplices = max(max_piece_simplices, simplices)
            elif kind == "overlap":
                num_overlap_tasks += 1
                total_overlap_points += points
                max_overlap_points = max(max_overlap_points, points)
                total_overlap_simplices += simplices
                max_overlap_simplices = max(max_overlap_simplices, simplices)

            if stats.wall_time_total is not None:
                t = float(stats.wall_time_total)
                sum_local_wall_time += t
                max_local_wall_time = max(max_local_wall_time, t)

            if stats.wall_time_rips is not None:
                t = float(stats.wall_time_rips)
                sum_local_rips_time += t
                max_local_rips_time = max(max_local_rips_time, t)

            if stats.wall_time_boundary is not None:
                t = float(stats.wall_time_boundary)
                sum_local_boundary_time += t
                max_local_boundary_time = max(max_local_boundary_time, t)

            if stats.wall_time_homology is not None:
                t = float(stats.wall_time_homology)
                sum_local_homology_time += t
                max_local_homology_time = max(max_local_homology_time, t)

        else:
            rips = getattr(result, "rips", None)
            if rips is not None:
                rips_stats = RipsStats.from_rips(rips)
                total_simplices += rips_stats.total_simplices
                max_simplices = max(max_simplices, rips_stats.total_simplices)
                max_points = max(max_points, rips_stats.num_points)

    mean_piece_points = (
        total_piece_points / num_piece_tasks
        if num_piece_tasks > 0
        else 0.0
    )
    mean_overlap_points = (
        total_overlap_points / num_overlap_tasks
        if num_overlap_tasks > 0
        else 0.0
    )
    mean_piece_simplices = (
        total_piece_simplices / num_piece_tasks
        if num_piece_tasks > 0
        else 0.0
    )
    mean_overlap_simplices = (
        total_overlap_simplices / num_overlap_tasks
        if num_overlap_tasks > 0
        else 0.0
    )

    return {
        "num_tasks": int(num_tasks),
        "num_piece_tasks": int(num_piece_tasks),
        "num_overlap_tasks": int(num_overlap_tasks),

        "total_local_simplices": int(total_simplices),
        "max_local_simplices": int(max_simplices),
        "max_local_points": int(max_points),
        "total_boundary_nnz": int(total_boundary_nnz),

        "total_piece_points": int(total_piece_points),
        "max_piece_points_local": int(max_piece_points),
        "mean_piece_points_local": float(mean_piece_points),
        "total_overlap_points": int(total_overlap_points),
        "max_overlap_points_local": int(max_overlap_points),
        "mean_overlap_points_local": float(mean_overlap_points),

        "total_piece_simplices": int(total_piece_simplices),
        "max_piece_simplices": int(max_piece_simplices),
        "mean_piece_simplices": float(mean_piece_simplices),
        "total_overlap_simplices": int(total_overlap_simplices),
        "max_overlap_simplices": int(max_overlap_simplices),
        "mean_overlap_simplices": float(mean_overlap_simplices),

        "sum_local_wall_time": float(sum_local_wall_time),
        "sum_local_rips_time": float(sum_local_rips_time),
        "sum_local_boundary_time": float(sum_local_boundary_time),
        "sum_local_homology_time": float(sum_local_homology_time),

        "max_local_wall_time": float(max_local_wall_time),
        "max_local_rips_time": float(max_local_rips_time),
        "max_local_boundary_time": float(max_local_boundary_time),
        "max_local_homology_time": float(max_local_homology_time),

        "sum_basis_time_dim_0": float(sum_basis_time_dim_0),
        "sum_basis_time_dim_1": float(sum_basis_time_dim_1),
        "sum_basis_time_dim_2": float(sum_basis_time_dim_2),
        "max_basis_time_dim_0": float(max_basis_time_dim_0),
        "max_basis_time_dim_1": float(max_basis_time_dim_1),
        "max_basis_time_dim_2": float(max_basis_time_dim_2)
    }
