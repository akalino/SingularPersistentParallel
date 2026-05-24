"""
Process-based local task execution.

This is separate from src.parallel.local so we can compare serial, threaded,
and process execution without changing the existing threaded implementation.

The goal is to avoid GIL contention for CPU-heavy local Rips / boundary /
homology computations.

Caveat:
    This first version passes the point-cloud array to worker processes. For
    very large arrays, this may add memory/pickling overhead. Later we can
    switch to memmap/shared-memory data.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from src.data.pointcloud import PointCloud
from src.parallel.local import LocalTask, LocalResult, compute_local_task, _prepare_local_tasks

_WORKER_CLOUD: PointCloud | None = None


def _init_worker_cloud(x: np.ndarray, metric: str) -> None:
    """
    Initialize one PointCloud per worker process.

    This avoids pickling the full array into every submitted task.
    """
    global _WORKER_CLOUD
    _WORKER_CLOUD = PointCloud(np.asarray(x), metric=metric)


def _compute_local_task_in_worker(task: LocalTask) -> LocalResult:
    """
    Worker entry point after _init_worker_cloud has run.
    """
    if _WORKER_CLOUD is None:
        raise RuntimeError("Worker cloud was not initialized.")
    return compute_local_task(_WORKER_CLOUD, task)


def run_tasks_processes(cloud, tasks, max_workers=None):
    """

    :param cloud: PointCloud
    :param tasks: task pieces
    :param max_workers: maximum number of workers
    :return: results of the individual tasks
    """
    task_list = _prepare_local_tasks(tasks)

    x = np.asarray(cloud.x)
    metric = getattr(cloud, "metric", "euclidean")
    results = {}

    with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_worker_cloud,
            initargs=(x, metric),
    ) as executor:
        future_to_task = {
            executor.submit(_compute_local_task_in_worker, task): task
            for task in task_list
        }

        for future in as_completed(future_to_task):
            task = future_to_task[future]
            results[task.task_id] = future.result()

    return results
