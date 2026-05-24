"""
Local persistence modules for a fixed 1D projection cover.

Given:
    - a point cloud
    - a scalar projection/filter
    - an epsilon schedule
    - a fixed interval-cover width

this pipeline:

    1. builds one fixed projection interval cover,
    2. extracts pieces and consecutive overlaps,
    3. computes persistence modules on each piece,
    4. computes persistence modules on each overlap.

This is the persistence-module analogue of local fixed-scale tasks.

It does not yet build overlap-to-piece module maps.
It does not yet perform Mayer-Vietoris assembly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict, Optional, Literal
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

from src.data.pointcloud import PointCloud
from src.covers.projection import CoordinateProjection
from src.covers.internal_covers import ProjectionIntervalCover
from src.covers.width import (CoverWidthChoice, width_from_target_num_pieces, width_from_multiplier)
from src.persistence.local import PersistenceComputationResult, run_persistence
from src.persistence.stats import (PersistenceTimingSummary,
                                   summarize_persistence_results,
                                   combine_persistence_summaries)

from src.scheduler.epsilon_schedule import EpsilonSchedule


LocalPersistenceRunner = Literal["serial", "threaded", "process"]


@dataclass
class LocalPersistenceTask:
    """
    One local persistence computation task.
    """

    task_id: str
    kind: str
    indices: np.ndarray

    def __post_init__(self):
        self.indices = np.asarray(self.indices, dtype=int)

        if self.indices.ndim != 1:
            raise ValueError("indices must be one-dimensional.")

        if self.kind not in {"piece", "overlap"}:
            raise ValueError(f"Unknown task kind {self.kind!r}.")


@dataclass
class LocalPersistence1DResult:
    """
    Result of computing persistence modules on all pieces and overlaps of a
    fixed 1D cover.
    """

    cloud: PointCloud
    projection: object
    schedule: EpsilonSchedule
    width: float
    width_choice: CoverWidthChoice | None
    max_homology_dim: int

    pieces: list[np.ndarray]
    overlaps: list[np.ndarray]

    piece_tasks: list[LocalPersistenceTask]
    overlap_tasks: list[LocalPersistenceTask]

    piece_results: Dict[str, PersistenceComputationResult]
    overlap_results: Dict[str, PersistenceComputationResult]

    wall_time_cover: float
    wall_time_pieces: float
    wall_time_overlaps: float
    wall_time_total: float

    piece_summary: PersistenceTimingSummary
    overlap_summary: PersistenceTimingSummary
    local_summary: Dict[str, float | int]

    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def epsilons(self) -> np.ndarray:
        return self.schedule.epsilons

    @property
    def all_results(self) -> Dict[str, PersistenceComputationResult]:
        out = {}
        out.update(self.piece_results)
        out.update(self.overlap_results)
        return out

    def piece_result(self, i: int) -> PersistenceComputationResult:
        return self.piece_results[self.piece_tasks[i].task_id]

    def overlap_result(self, i: int) -> PersistenceComputationResult:
        return self.overlap_results[self.overlap_tasks[i].task_id]

    def summary(self) -> str:
        return (
            "LocalPersistence1DResult("
            f"num_scales={len(self.epsilons)}, "
            f"eps_min={float(self.epsilons[0]):.6g}, "
            f"eps_max={float(self.epsilons[-1]):.6g}, "
            f"width={self.width:.6g}, "
            f"num_pieces={len(self.pieces)}, "
            f"num_overlaps={len(self.overlaps)}, "
            f"max_homology_dim={self.max_homology_dim}, "
            f"wall_time_total={self.wall_time_total:.4f}s"
            ")"
        )


def default_persistence_cover_width(
    schedule: EpsilonSchedule,
    *,
    width_multiplier: float = 4.0,
) -> float:
    """
    Choose a fixed cover width from the maximum epsilon.

    For the current 1D path-nerve setup, width should be larger than
    2 * max_epsilon.
    """
    if width_multiplier <= 2.0:
        raise ValueError("width_multiplier must be > 2.0.")

    return float(width_multiplier * np.max(schedule.epsilons))


def make_piece_persistence_tasks(
    pieces: list[np.ndarray],
    *,
    prefix: str = "piece",
) -> list[LocalPersistenceTask]:
    tasks: list[LocalPersistenceTask] = []

    for i, indices in enumerate(pieces):
        indices = np.asarray(indices, dtype=int)
        if len(indices) == 0:
            continue
        tasks.append(
            LocalPersistenceTask(
                task_id=f"{prefix}_{i}",
                kind="piece",
                indices=indices,
            )
        )

    return tasks


def make_overlap_persistence_tasks(
    overlaps: list[np.ndarray],
    *,
    prefix: str = "overlap",
) -> list[LocalPersistenceTask]:
    tasks: list[LocalPersistenceTask] = []

    for i, indices in enumerate(overlaps):
        indices = np.asarray(indices, dtype=int)
        if len(indices) == 0:
            continue
        tasks.append(
            LocalPersistenceTask(
                task_id=f"{prefix}_{i}",
                kind="overlap",
                indices=indices,
            )
        )

    return tasks


_PERSISTENCE_WORKER_CLOUD: PointCloud | None = None


def _local_persistence_task_cost(task: LocalPersistenceTask) -> tuple[int, int]:
    """
    Cheap scheduling proxy for local persistence work.

    The actual cost depends on simplex counts and GF(2) elimination, but local
    point count is the best available estimate before building complexes.
    """
    n = int(len(task.indices))
    return (n * n, n)


def _prepare_local_persistence_tasks(
    tasks: list[LocalPersistenceTask],
) -> list[LocalPersistenceTask]:
    """Drop empty tasks and submit heavier tasks first."""
    task_list = [task for task in tasks if len(task.indices) > 0]
    task_list.sort(key=_local_persistence_task_cost, reverse=True)
    return task_list


def _init_persistence_worker_cloud(x: np.ndarray, metric: str) -> None:
    """Initialize one PointCloud per worker process."""
    global _PERSISTENCE_WORKER_CLOUD
    _PERSISTENCE_WORKER_CLOUD = PointCloud(np.asarray(x), metric=metric)


def _run_one_local_persistence_task(
    x: np.ndarray | None,
    metric: str | None,
    task: LocalPersistenceTask,
    *,
    schedule: EpsilonSchedule,
    max_homology_dim: int,
) -> tuple[str, PersistenceComputationResult]:
    """
    Worker helper for threaded/process local persistence.

    Process workers initialize the full point cloud once per process via
    _init_persistence_worker_cloud, avoiding repeated serialization of the
    full array for every submitted task. Threads receive the in-process array.
    """
    if _PERSISTENCE_WORKER_CLOUD is not None:
        cloud = _PERSISTENCE_WORKER_CLOUD
    else:
        if x is None or metric is None:
            raise RuntimeError("Local persistence worker cloud was not initialized.")
        cloud = PointCloud(np.asarray(x), metric=metric)

    view = cloud.subset(task.indices)

    result = run_persistence(
        view,
        schedule=schedule,
        max_homology_dim=max_homology_dim,
        metadata={
            "task_id": task.task_id,
            "kind": task.kind,
            "num_points": int(len(task.indices)),
            "runner_worker": True,
        },
    )

    return task.task_id, result


def _run_tasks_serial(
    cloud: PointCloud,
    tasks: list[LocalPersistenceTask],
    *,
    schedule: EpsilonSchedule,
    max_homology_dim: int,
) -> Dict[str, PersistenceComputationResult]:
    """
    Serial task runner.

    Keep this simple for now. Process/thread runners can be added later after
    the module-level workflow is correct.
    """
    results: Dict[str, PersistenceComputationResult] = {}

    for task in _prepare_local_persistence_tasks(tasks):
        view = cloud.subset(task.indices)

        results[task.task_id] = run_persistence(
            view,
            schedule=schedule,
            max_homology_dim=max_homology_dim,
            metadata={
                "task_id": task.task_id,
                "kind": task.kind,
                "num_points": int(len(task.indices)),
            },
        )

    return results


def _run_tasks_parallel(
    cloud: PointCloud,
    tasks: list[LocalPersistenceTask],
    *,
    schedule: EpsilonSchedule,
    max_homology_dim: int,
    runner: LocalPersistenceRunner,
    max_workers: Optional[int],
) -> Dict[str, PersistenceComputationResult]:
    """
    Run local persistence tasks using threads or processes.
    """
    if runner not in {"threaded", "process"}:
        raise ValueError(f"Expected threaded/process runner, got {runner!r}.")

    task_list = _prepare_local_persistence_tasks(tasks)
    if len(task_list) == 0:
        return {}

    x = np.asarray(cloud.x)
    metric = getattr(cloud, "metric", "euclidean")

    results: Dict[str, PersistenceComputationResult] = {}

    if runner == "threaded":
        executor = ThreadPoolExecutor(max_workers=max_workers)
        submit_x = x
        submit_metric = metric
    else:
        executor = ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_persistence_worker_cloud,
            initargs=(x, metric),
        )
        submit_x = None
        submit_metric = None

    with executor:
        future_to_task = {
            executor.submit(
                _run_one_local_persistence_task,
                submit_x,
                submit_metric,
                task,
                schedule=schedule,
                max_homology_dim=max_homology_dim,
            ): task
            for task in task_list
        }

        for future in as_completed(future_to_task):
            task_id, result = future.result()
            results[task_id] = result

    return results


def _run_tasks(
    cloud: PointCloud,
    tasks: list[LocalPersistenceTask],
    *,
    schedule: EpsilonSchedule,
    max_homology_dim: int,
    runner: LocalPersistenceRunner,
    max_workers: Optional[int],
) -> Dict[str, PersistenceComputationResult]:
    """
    Dispatch local persistence tasks using the requested runner.
    """
    if runner == "serial":
        return _run_tasks_serial(
            cloud,
            tasks,
            schedule=schedule,
            max_homology_dim=max_homology_dim,
        )

    if runner in {"threaded", "process"}:
        return _run_tasks_parallel(
            cloud,
            tasks,
            schedule=schedule,
            max_homology_dim=max_homology_dim,
            runner=runner,
            max_workers=max_workers,
        )

    raise ValueError(f"Unknown local persistence runner: {runner!r}.")


def run_local_persistence_1d(
    cloud: PointCloud,
    *,
    schedule: EpsilonSchedule,
    projection: object | None = None,
    width: Optional[float] = None,
    width_multiplier: float = 4.0,
    target_num_pieces: Optional[int] = None,
    min_width_multiplier: Optional[float] = 2.05,
    max_homology_dim: int = 1,
    require_path_nerve: bool = True,
    runner: LocalPersistenceRunner = "serial",
    max_workers: Optional[int] = None
) -> LocalPersistence1DResult:
    """
    Compute local persistence modules on a fixed 1D interval cover.

    Args:
        cloud:
            Input point cloud.

        schedule:
            Epsilon schedule.

        projection:
            Scalar projection/filter. Defaults to CoordinateProjection(0).

        width:
            Fixed interval-cover width. If omitted, use
            width_multiplier * max(schedule.epsilons).

        width_multiplier:
            Used only when width is None.

        max_homology_dim:
            Compute H_0 through H_max.

        require_path_nerve:
            If True, require width > 2 * max_epsilon. This matches the current
            path-like 1D cover assumptions.

    Returns:
        LocalPersistence1DResult.
    """
    if max_homology_dim < 0:
        raise ValueError("max_homology_dim must be nonnegative.")

    max_epsilon = float(np.max(schedule.epsilons))

    width_choice = None

    if projection is None:
        projection = CoordinateProjection(j=0)

    if width is None:
        if target_num_pieces is not None:
            values = projection.values(cloud)
            width_choice = width_from_target_num_pieces(
                values,
                max_epsilon=max_epsilon,
                target_num_pieces=target_num_pieces,
                min_width_multiplier=min_width_multiplier,
            )
            width = width_choice.width
        else:
            width_choice = width_from_multiplier(
                max_epsilon=max_epsilon,
                width_multiplier=width_multiplier,
            )
            width = width_choice.width

    width = float(width)

    if width <= max_epsilon:
        raise ValueError("width must be larger than max(schedule.epsilons).")

    if require_path_nerve and width <= 2.0 * max_epsilon:
        raise ValueError(
            "For the current 1D path-nerve persistence setup, use "
            "width > 2 * max(schedule.epsilons)."
        )

    total_start = perf_counter()

    cover_start = perf_counter()

    cover = ProjectionIntervalCover(
        projection=projection,
        epsilon=max_epsilon,
        width=width,
    )

    pieces, overlaps = cover.cover(cloud)

    wall_time_cover = perf_counter() - cover_start

    piece_tasks = make_piece_persistence_tasks(pieces)
    overlap_tasks = make_overlap_persistence_tasks(overlaps)

    local_start = perf_counter()
    all_tasks = piece_tasks + overlap_tasks
    all_results = _run_tasks(
        cloud,
        all_tasks,
        schedule=schedule,
        max_homology_dim=max_homology_dim,
        runner=runner,
        max_workers=max_workers,
    )
    wall_time_local = perf_counter() - local_start

    piece_results = {
        task.task_id: all_results[task.task_id]
        for task in piece_tasks
        if task.task_id in all_results
    }
    overlap_results = {
        task.task_id: all_results[task.task_id]
        for task in overlap_tasks
        if task.task_id in all_results
    }

    # Keep the existing result schema while removing the old scheduling barrier
    # between pieces and overlaps. The combined local wall time is attributed to
    # pieces and overlaps is set to zero to avoid double counting.
    wall_time_pieces = wall_time_local
    wall_time_overlaps = 0.0
    wall_time_total = perf_counter() - total_start

    piece_summary = summarize_persistence_results(piece_results)
    overlap_summary = summarize_persistence_results(overlap_results)
    local_summary = combine_persistence_summaries({
        "piece": piece_summary,
        "overlap": overlap_summary
    })

    return LocalPersistence1DResult(
        cloud=cloud,
        projection=projection,
        schedule=schedule,
        width=width,
        width_choice=width_choice,
        max_homology_dim=max_homology_dim,
        pieces=pieces,
        overlaps=overlaps,
        piece_tasks=piece_tasks,
        overlap_tasks=overlap_tasks,
        piece_results=piece_results,
        overlap_results=overlap_results,
        piece_summary=piece_summary,
        overlap_summary=overlap_summary,
        local_summary=local_summary,
        wall_time_cover=wall_time_cover,
        wall_time_pieces=wall_time_pieces,
        wall_time_overlaps=wall_time_overlaps,
        wall_time_total=wall_time_total,
        metadata={
            "max_epsilon": max_epsilon,
            "width_multiplier": width_multiplier,
            "width_choice": None if width_choice is None else width_choice.as_dict(),
            "require_path_nerve": require_path_nerve,
            "runner": runner,
            "max_workers": max_workers
        },
    )
