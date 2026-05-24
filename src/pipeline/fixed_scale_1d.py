r"""
Prior to building full $\epsilon$ persistence and barcodes,
run a smaller pipeline on the 1D representations.
This tests for latency and memory scaling.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, Literal, Optional

import numpy as np

from src.data.pointcloud import PointCloud
from src.covers.internal_covers import ProjectionIntervalCover
from src.covers.projection import CoordinateProjection
from src.parallel.local import (
    LocalResult,
    make_piece_tasks,
    make_overlap_tasks,
    run_tasks_serial,
    run_tasks_threaded,
)
from src.parallel.process import run_tasks_processes
from src.assemble.mv_assembly import MVAssemblyResult, assemble_1d_mayer_vietoris

from src.complexes.rips import build_rips_complex
from src.complexes.boundary import build_boundary_matrices, check_chain_complex
from src.complexes.homology import compute_homology
from src.metrics.stats import CoverStats, summarize_local_results


RunnerName = Literal["serial", "threaded", "process"]

@dataclass
class DirectHomologyResult:
    """
    result container for direct homology computation
    """
    betti: Dict[int, int]
    wall_time: float


@dataclass
class FixedScale1DResult:
    """
    container for fixed scale homology computation
    """
    cloud: PointCloud
    projection: object
    epsilon: float
    width: float
    max_homology_dim: int
    runner: RunnerName
    max_workers: Optional[int]

    pieces: list[np.ndarray]
    overlaps: list[np.ndarray]

    local_results: Dict[str, LocalResult]
    piece_task_ids: list[str]
    overlap_task_ids: list[str]

    mv: MVAssemblyResult
    direct: Optional[DirectHomologyResult]

    wall_time_cover: float
    wall_time_local: float
    wall_time_assembly: float
    wall_time_total: float

    cover_stats: CoverStats
    local_summary: Dict[str, Any]

    def mv_betti(self) -> Dict[int, int]:
        return {
            k: self.mv.betti[k]
            for k in range(self.max_homology_dim +1)
        }

    def direct_betti(self) -> Optional[Dict[int, int]]:
        if self.direct is None:
            return None
        return self.direct.betti

    def summary(self) -> str:
        parts = [
            "FixedScale1DResult(",
            f"n={self.cloud.n}",
            f"d={self.cloud.d}",
            f"epsilon={self.epsilon}",
            f"width={self.width}",
            f"max_homology_dim={self.max_homology_dim}",
            f"runner={self.runner}",
            f"num_pieces={len(self.pieces)}",
            f"num_overlaps={len(self.overlaps)}",
            f"mv_betti={self.mv_betti()}",
            f"wall_time_total={self.wall_time_total:.4f}s",
            ")",
        ]
        return ", ".join(parts)


def _direct_global_homology(
    cloud: PointCloud,
    epsilon: float,
    max_homology_dim: int,
) -> DirectHomologyResult:
    """
    Direct global homology for small sanity checks.
    This should be avoided for large point clouds.
    """
    start = perf_counter()

    rips = build_rips_complex(
        cloud,
        epsilon=epsilon,
        max_dim=max_homology_dim + 1,
    )
    boundaries = build_boundary_matrices(rips)

    if not check_chain_complex(boundaries):
        raise ValueError("Direct global boundary matrices failed d d = 0.")

    homology = compute_homology(
        rips,
        boundaries,
        max_dim=max_homology_dim,
    )

    betti = {
        k: homology.beta(k)
        for k in range(max_homology_dim + 1)
    }

    return DirectHomologyResult(
        betti=betti,
        wall_time=perf_counter() - start,
    )


def _run_local_tasks(cloud: PointCloud, tasks,
                     runner: RunnerName, max_workers: Optional[int]) -> Dict[str, LocalResult]:
    if runner == "serial":
        return run_tasks_serial(cloud, tasks)
    if runner == "threaded":
        return run_tasks_threaded(cloud, tasks, max_workers=max_workers)
    if runner == "process":
        return run_tasks_processes(cloud, tasks, max_workers=max_workers)
    raise ValueError(f"Unknown runner: {runner}")


def run_fixed_scale_1d_mv(
    cloud: PointCloud,
    *,
    projection: object | None = None,
    epsilon: float,
    width: float,
    max_homology_dim: int,
    runner: RunnerName = "serial",
    max_workers: Optional[int] = None,
    compare_direct: bool = False,
    require_path_nerve: bool = True,
) -> FixedScale1DResult:
    """
    Run the fixed-scale 1D Mayer-Vietoris pipeline.

    Args:
        cloud:
            Input point cloud.

        projection:
            Scalar projection/filter. Defaults to CoordinateProjection(0).

        epsilon:
            Rips scale and cover overlap scale.

        width:
            Interval width for the projection cover.

        max_homology_dim:
            Compute Betti numbers beta_0 through beta_max_homology_dim.

        runner:
            "serial" or "threaded" local task execution.

        max_workers:
            Worker count for threaded runner.

        compare_direct:
            If True, also compute direct global homology. Use only for small clouds.

        require_path_nerve:
            If True, require width > 2 * epsilon. This is the regime where
            consecutive interval overlaps are the only interval overlaps, matching
            the 1D path-nerve assembly currently implemented.

    Returns:
        FixedScale1DResult.
    """
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative.")

    if width <= epsilon:
        raise ValueError("width must be larger than epsilon.")

    if require_path_nerve and width <= 2 * epsilon:
        raise ValueError(
            "For the current 1D Mayer-Vietoris assembly, use width > 2 * epsilon "
            "so that only consecutive intervals overlap."
        )

    if max_homology_dim < 0:
        raise ValueError("max_homology_dim must be nonnegative.")

    if projection is None:
        projection = CoordinateProjection(j=0)

    total_start = perf_counter()

    cover_start = perf_counter()

    cover = ProjectionIntervalCover(
        projection=projection,
        epsilon=epsilon,
        width=width,
    )

    pieces, overlaps = cover.cover(cloud)

    wall_time_cover = perf_counter() - cover_start

    piece_tasks = make_piece_tasks(
        pieces,
        epsilon=epsilon,
        max_homology_dim=max_homology_dim,
        prefix="piece",
    )

    overlap_tasks = make_overlap_tasks(
        overlaps,
        epsilon=epsilon,
        max_homology_dim=max_homology_dim,
        prefix="overlap",
    )

    all_tasks = piece_tasks + overlap_tasks

    local_start = perf_counter()
    local_results = _run_local_tasks(
        cloud=cloud,
        tasks=all_tasks,
        runner=runner,
        max_workers=max_workers,
    )
    wall_time_local = perf_counter() - local_start

    piece_results = [
        local_results[task.task_id]
        for task in piece_tasks
    ]

    overlap_results = [
        local_results[task.task_id]
        for task in overlap_tasks
    ]

    assembly_start = perf_counter()
    mv = assemble_1d_mayer_vietoris(
        pieces=piece_results,
        overlaps=overlap_results,
        max_homology_dim=max_homology_dim,
    )
    wall_time_assembly = perf_counter() - assembly_start

    direct = None
    if compare_direct:
        direct = _direct_global_homology(
            cloud=cloud,
            epsilon=epsilon,
            max_homology_dim=max_homology_dim,
        )

    wall_time_total = perf_counter() - total_start
    cover_stats = CoverStats.from_cover(pieces, overlaps)
    local_summary = summarize_local_results(local_results)

    return FixedScale1DResult(
        cloud=cloud,
        projection=projection,
        epsilon=epsilon,
        width=width,
        max_homology_dim=max_homology_dim,
        runner=runner,
        max_workers=max_workers,
        pieces=pieces,
        overlaps=overlaps,
        local_results=local_results,
        piece_task_ids=[task.task_id for task in piece_tasks],
        overlap_task_ids=[task.task_id for task in overlap_tasks],
        mv=mv,
        direct=direct,
        wall_time_cover=wall_time_cover,
        wall_time_local=wall_time_local,
        wall_time_assembly=wall_time_assembly,
        wall_time_total=wall_time_total,
        cover_stats=cover_stats,
        local_summary=local_summary
    )
