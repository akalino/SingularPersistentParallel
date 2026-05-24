"""
Local tasks for parallel VR workflow.
This defines the tasks that can be computed in independent pieces:
  - for a subset of points:
    - build Rips complex
    - build boundary matrices
    - find homology bases
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from src.complexes.rips import RipsComplex, build_rips_complex
from src.complexes.boundary import BoundaryMatrices, build_boundary_matrices, check_chain_complex
from src.complexes.homology import compute_homology, HomologyResult
from src.complexes.homology_basis import HomologyBasis, compute_homology_basis
from src.data.pointcloud import PointCloud
from src.metrics.stats import (current_memory_mb,
                               RipsStats,
                               BoundaryStats,
                               HomologyStats,
                               LocalComputationStats)


TaskType = Literal["piece", "overlap"]


@dataclass
class LocalTask:
    """
    Single local Rips and homology task.
    """
    task_id: str
    kind: TaskType
    indices: np.ndarray
    epsilon: float
    max_homology_dim: int

    @property
    def rips_max_dim(self) -> int:
        r"""
        Computing $H_k$ needs $\partial_{k+1}$ so bump the dim.
        :return: int, max dim plus one.
        """
        return self.max_homology_dim + 1


@dataclass
class LocalResult:
    """
    container for local results
    """
    task: TaskType
    rips: RipsComplex
    boundaries: BoundaryMatrices
    homology: HomologyResult
    bases: Dict[int, HomologyBasis]
    stats: LocalComputationStats | None = None


def compute_local_task(cloud: PointCloud, task: LocalTask) -> LocalResult:
    """
    Run one local computation.

    This is the function that should eventually be mapped across workers.
    """
    memory_before = current_memory_mb()
    total_start = perf_counter()

    view = cloud.subset(task.indices)

    rips_start = perf_counter()
    rips = build_rips_complex(
        view,
        epsilon=task.epsilon,
        max_dim=task.rips_max_dim,
    )
    wall_time_rips = perf_counter() - rips_start

    boundary_start = perf_counter()
    boundaries = build_boundary_matrices(rips)
    wall_time_boundary = perf_counter() - boundary_start

    if not check_chain_complex(boundaries):
        raise ValueError(f"Boundary matrices failed d d = 0 for task {task.task_id}.")

    homology_start = perf_counter()
    homology = compute_homology(
        rips,
        boundaries,
        max_dim=task.max_homology_dim,
    )

    bases = {}
    basis_times_by_dim = {}

    for k in range(task.max_homology_dim + 1):
        basis_start = perf_counter()
        bases[k] = compute_homology_basis(boundaries, k)
        basis_times_by_dim[k] = perf_counter() - basis_start

    wall_time_homology = perf_counter() - homology_start

    wall_time_total = perf_counter() - total_start
    memory_after = current_memory_mb()

    stats = LocalComputationStats(
        task_id=task.task_id,
        kind=task.kind,
        num_input_points=int(len(task.indices)),
        rips=RipsStats.from_rips(rips),
        boundaries=BoundaryStats.from_boundaries(boundaries),
        homology=HomologyStats.from_homology(homology, bases),
        wall_time_total=wall_time_total,
        wall_time_rips=wall_time_rips,
        wall_time_boundary=wall_time_boundary,
        wall_time_homology=wall_time_homology,
        memory_before_mb=memory_before,
        memory_after_mb=memory_after,
        basis_times_by_dim=basis_times_by_dim
    )

    return LocalResult(
        task=task,
        rips=rips,
        boundaries=boundaries,
        homology=homology,
        bases=bases,
        stats=stats,
    )


def _local_task_cost(task: LocalTask) -> tuple[int, int]:
    """
    Cheap scheduling proxy for local VR work.

    VR/boundary/homology cost grows faster than linearly in local point count,
    so largest tasks should be submitted first to reduce tail idling.
    """
    n = int(len(task.indices))
    return (n ** (task.rips_max_dim + 1), n)


def _prepare_local_tasks(tasks: Iterable[LocalTask]) -> List[LocalTask]:
    """
    Drop empty local tasks and submit heavier tasks first.
    """
    task_list = [task for task in tasks if len(task.indices) > 0]
    task_list.sort(key=_local_task_cost, reverse=True)
    return task_list


def run_tasks_serial(cloud: PointCloud, tasks: Iterable[LocalTask]) -> Dict[str, LocalResult]:
    """
    Run local tasks serially for testing purposes/benchmarking speed.

    :param cloud: Input point cloud.
    :param tasks: Iterable of task objects.
    :return: Dict of results.
    """
    results: Dict[str, LocalResult] = {}
    for task in _prepare_local_tasks(tasks):
        results[task.task_id] = compute_local_task(cloud, task)
    return results



def run_tasks_threaded(cloud: PointCloud, tasks: Iterable[LocalTask],
                       max_workers: Optional[int] = None) -> LocalResult:
    """
    Run local tasks with a ThreadPoolExecutor.
    This avoids pickling issues with GUDHI objects for the time being.

    #TODO(owner=@akalino, topic=parallel): add a process-based backend
    :param cloud: Input point cloud.
    :param tasks: Iterable of task objects.
    :param max_workers: Number of threads.
    :return: LocalResult object.
    """
    task_list = _prepare_local_tasks(tasks)
    results: Dict[str, LocalResult] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_task = {
            executor.submit(compute_local_task, cloud, task): task
            for task in task_list
        }
        for future in as_completed(future_task):
            task = future_task[future]
            results[task.task_id] = future.result()

    return results


def make_piece_tasks(pieces: List[np.ndarray], epsilon: float,
                     max_homology_dim: int, prefix: str = "piece") -> List[LocalTask]:
    """
    Naming convention for pieces tasks.

    :param pieces: list of piece indices.
    :param epsilon: rips eps.
    :param max_homology_dim: max homology dim.
    :param prefix: string for piece.
    :return: list of local task objects.
    """
    tasks = []
    for i, indices in enumerate(pieces):
        indices = np.asarray(indices, dtype=int)
        if len(indices) == 0:
            continue
        tasks.append(
            LocalTask(
                task_id=f"{prefix}_{i}",
                kind="piece",
                indices=indices,
                epsilon=epsilon,
                max_homology_dim=max_homology_dim
            )
        )
    return tasks


def make_overlap_tasks(overlaps: List[np.ndarray], epsilon: float,
                       max_homology_dim: int, prefix: str = "overlap") -> List[LocalTask]:
    """
    Naming convention for overlap tasks.

    :param overlaps: list of overlap indices.
    :param epsilon: rips eps.
    :param max_homology_dim: max homology dim.
    :param prefix: string for overlap.
    :return: list of local task objects.
    """
    tasks = []
    for i, indices in enumerate(overlaps):
        indices = np.asarray(indices, dtype=int)
        if len(indices) == 0:
            continue
        tasks.append(
            LocalTask(
                task_id=f"{prefix}_{i}",
                kind="overlap",
                indices=indices,
                epsilon=epsilon,
                max_homology_dim=max_homology_dim
            )
        )
    return tasks
