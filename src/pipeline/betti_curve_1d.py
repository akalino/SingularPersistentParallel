"""
Betti curves from repeated fixed-scale 1D Mayer-Vietoris runs.
This is a bridge between fixed-scale homology and full persistence/barcodes.

For each epsilon in a schedule, run:

    run_fixed_scale_1d_mv(..., epsilon=epsilon, width=width_multiplier * epsilon)

and collect beta_k(epsilon).

Important:
    This is not yet a persistence module or barcode computation. It does not
    construct structure maps between scales. It only computes Betti numbers at
    each scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Dict, Optional

import numpy as np

from src.data.pointcloud import PointCloud
from src.scheduler.epsilon_schedule import EpsilonSchedule, widths_for_schedule
from src.pipeline.fixed_scale_1d import (
    FixedScale1DResult,
    RunnerName,
    run_fixed_scale_1d_mv,
)


@dataclass
class BettiCurve1DResult:
    """
    container for Betti curve results
    """
    cloud: PointCloud
    projection: object
    schedule: EpsilonSchedule
    width_multiplier: float
    max_homology_dim: int
    runner: RunnerName
    max_workers: Optional[int]

    per_scale_results: list[FixedScale1DResult]
    betti_by_dim: Dict[int, np.ndarray]
    direct_betti_by_dim: Optional[Dict[int, np.ndarray]]

    wall_time_total: float

    @property
    def epsilons(self) -> np.ndarray:
        """

        :return: schedule values in an array
        """
        return self.schedule.epsilons

    def beta(self, k: int) -> np.ndarray:
        """

        :param k: index int
        :return: array of Betti numbers
        """
        return self.betti_by_dim[k]

    def as_rows(self) -> list[dict]:
        """
        Return one row per epsilon, useful for CSV export.
        """
        rows = []

        for i, eps in enumerate(self.epsilons):
            row = {
                "epsilon": float(eps),
                "width": float(self.per_scale_results[i].width),
                "num_pieces": len(self.per_scale_results[i].pieces),
                "num_overlaps": len(self.per_scale_results[i].overlaps),
                "wall_time_total": self.per_scale_results[i].wall_time_total,
                "wall_time_local": self.per_scale_results[i].wall_time_local,
                "wall_time_assembly": self.per_scale_results[i].wall_time_assembly,
            }

            for k in range(self.max_homology_dim + 1):
                row[f"beta_{k}"] = int(self.betti_by_dim[k][i])

                if self.direct_betti_by_dim is not None:
                    row[f"direct_beta_{k}"] = int(self.direct_betti_by_dim[k][i])

            rows.append(row)

        return rows

    def summary(self) -> str:
        """

        :return: summary string for logging
        """
        pieces = [
            "BettiCurve1DResult(",
            f"num_scales={len(self.epsilons)}",
            f"eps_min={float(self.epsilons[0]):.6g}",
            f"eps_max={float(self.epsilons[-1]):.6g}",
            f"max_homology_dim={self.max_homology_dim}",
            f"runner={self.runner}",
            f"wall_time_total={self.wall_time_total:.4f}s",
            ")",
        ]
        return ", ".join(pieces)


def run_betti_curve_1d_mv(
    cloud: PointCloud,
    *,
    projection: object,
    schedule: EpsilonSchedule,
    width_multiplier: float = 4.0,
    max_homology_dim: int = 1,
    runner: RunnerName = "serial",
    max_workers: Optional[int] = None,
    compare_direct: bool = False,
    require_path_nerve: bool = True,
    stop_on_error: bool = True,
) -> BettiCurve1DResult:
    """
    Compute Betti curves by repeated fixed-scale 1D MV assembly.

    Args:
        cloud:
            Input point cloud.

        projection:
            Scalar projection/filter for the interval cover.

        schedule:
            EpsilonSchedule containing increasing epsilon values.

        width_multiplier:
            Interval width is width_multiplier * epsilon.

        max_homology_dim:
            Compute beta_0 through beta_max_homology_dim.

        runner:
            Local-task runner: "serial", "threaded", or "process", depending
            on what fixed_scale_1d supports.

        max_workers:
            Worker count for threaded/process runners.

        compare_direct:
            If True, compute direct global homology at each scale. Use only
            for small clouds.

        require_path_nerve:
            Keep True for the current 1D MV assembly.

        stop_on_error:
            If True, fail immediately. If False, record failed scales as NaN-like
            -1 entries. For now, True is recommended.

    Returns:
        BettiCurve1DResult.
    """
    if max_homology_dim < 0:
        raise ValueError("max_homology_dim must be nonnegative.")

    widths = widths_for_schedule(
        schedule,
        width_multiplier=width_multiplier,
    )

    total_start = perf_counter()

    per_scale_results: list[FixedScale1DResult] = []

    betti_values = {
        k: []
        for k in range(max_homology_dim + 1)
    }

    direct_values = (
        {
            k: []
            for k in range(max_homology_dim + 1)
        }
        if compare_direct
        else None
    )

    for eps, width in zip(schedule.epsilons, widths):
        try:
            result = run_fixed_scale_1d_mv(
                cloud,
                projection=projection,
                epsilon=float(eps),
                width=float(width),
                max_homology_dim=max_homology_dim,
                runner=runner,
                max_workers=max_workers,
                compare_direct=compare_direct,
                require_path_nerve=require_path_nerve,
            )

            per_scale_results.append(result)

            mv_betti = result.mv_betti()
            for k in range(max_homology_dim + 1):
                betti_values[k].append(int(mv_betti[k]))

            if compare_direct:
                direct = result.direct_betti()
                if direct is None:
                    raise ValueError("compare_direct=True but direct result is None.")

                assert direct_values is not None
                for k in range(max_homology_dim + 1):
                    direct_values[k].append(int(direct[k]))

        except Exception as e:
            print("Logging a failure:", e)
            if stop_on_error:
                raise

            # Keep array lengths aligned. This mode is mainly for exploratory
            # experiments where some scales may fail.
            for k in range(max_homology_dim + 1):
                betti_values[k].append(-1)

            if compare_direct:
                assert direct_values is not None
                for k in range(max_homology_dim + 1):
                    direct_values[k].append(-1)

    wall_time_total = perf_counter() - total_start

    betti_by_dim = {
        k: np.asarray(v, dtype=int)
        for k, v in betti_values.items()
    }

    direct_betti_by_dim = None
    if direct_values is not None:
        direct_betti_by_dim = {
            k: np.asarray(v, dtype=int)
            for k, v in direct_values.items()
        }

    return BettiCurve1DResult(
        cloud=cloud,
        projection=projection,
        schedule=schedule,
        width_multiplier=width_multiplier,
        max_homology_dim=max_homology_dim,
        runner=runner,
        max_workers=max_workers,
        per_scale_results=per_scale_results,
        betti_by_dim=betti_by_dim,
        direct_betti_by_dim=direct_betti_by_dim,
        wall_time_total=wall_time_total,
    )
