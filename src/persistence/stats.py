"""
Summary statistics for persistence computations.

These helpers aggregate timing and size information from
PersistenceComputationResult objects.

Primary use:
    local_persistence_1d computes persistence on many pieces and overlaps.
    This module summarizes where that time goes.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict

from src.persistence.local import PersistenceComputationResult


@dataclass
class PersistenceTimingSummary:
    num_results: int

    sum_total_time: float
    sum_scales_time: float
    sum_maps_time: float

    sum_rips_time: float
    sum_boundary_time: float
    sum_homology_time: float

    max_total_time: float
    max_scales_time: float
    max_maps_time: float

    max_rips_time: float
    max_boundary_time: float
    max_homology_time: float

    max_num_points: int
    max_num_simplices: int
    sum_num_simplices_over_scales: int

    def as_dict(self, prefix: str = "") -> Dict[str, float | int]:
        data = asdict(self)

        if prefix:
            return {
                f"{prefix}_{key}": value
                for key, value in data.items()
            }

        return data


def _rips_total_simplices(scale_data) -> int:
    """
    Count total simplices in a RipsComplex stored inside PersistenceScaleData.
    """
    total = 0

    for simplices in scale_data.rips.simplices.values():
        total += len(simplices)

    return int(total)


def summarize_persistence_results(
    results: Dict[str, PersistenceComputationResult],
) -> PersistenceTimingSummary:
    """
    Aggregate timing and size information over many persistence computations.

    Args:
        results:
            Dict mapping task_id -> PersistenceComputationResult.

    Returns:
        PersistenceTimingSummary.
    """
    if len(results) == 0:
        return PersistenceTimingSummary(
            num_results=0,
            sum_total_time=0.0,
            sum_scales_time=0.0,
            sum_maps_time=0.0,
            sum_rips_time=0.0,
            sum_boundary_time=0.0,
            sum_homology_time=0.0,
            max_total_time=0.0,
            max_scales_time=0.0,
            max_maps_time=0.0,
            max_rips_time=0.0,
            max_boundary_time=0.0,
            max_homology_time=0.0,
            max_num_points=0,
            max_num_simplices=0,
            sum_num_simplices_over_scales=0,
        )

    sum_total_time = 0.0
    sum_scales_time = 0.0
    sum_maps_time = 0.0

    sum_rips_time = 0.0
    sum_boundary_time = 0.0
    sum_homology_time = 0.0

    max_total_time = 0.0
    max_scales_time = 0.0
    max_maps_time = 0.0

    max_rips_time = 0.0
    max_boundary_time = 0.0
    max_homology_time = 0.0

    max_num_points = 0
    max_num_simplices = 0
    sum_num_simplices_over_scales = 0

    for result in results.values():
        total_time = float(result.wall_time_total)
        scales_time = float(result.wall_time_scales)
        maps_time = float(result.wall_time_maps)

        sum_total_time += total_time
        sum_scales_time += scales_time
        sum_maps_time += maps_time

        max_total_time = max(max_total_time, total_time)
        max_scales_time = max(max_scales_time, scales_time)
        max_maps_time = max(max_maps_time, maps_time)

        if hasattr(result.cloud, "n"):
            max_num_points = max(max_num_points, int(result.cloud.n))

        for scale_data in result.scale_data:
            rips_time = float(scale_data.wall_time_rips)
            boundary_time = float(scale_data.wall_time_boundary)
            homology_time = float(scale_data.wall_time_homology)

            sum_rips_time += rips_time
            sum_boundary_time += boundary_time
            sum_homology_time += homology_time

            max_rips_time = max(max_rips_time, rips_time)
            max_boundary_time = max(max_boundary_time, boundary_time)
            max_homology_time = max(max_homology_time, homology_time)

            num_simplices = _rips_total_simplices(scale_data)
            max_num_simplices = max(max_num_simplices, num_simplices)
            sum_num_simplices_over_scales += num_simplices

    return PersistenceTimingSummary(
        num_results=int(len(results)),
        sum_total_time=float(sum_total_time),
        sum_scales_time=float(sum_scales_time),
        sum_maps_time=float(sum_maps_time),
        sum_rips_time=float(sum_rips_time),
        sum_boundary_time=float(sum_boundary_time),
        sum_homology_time=float(sum_homology_time),
        max_total_time=float(max_total_time),
        max_scales_time=float(max_scales_time),
        max_maps_time=float(max_maps_time),
        max_rips_time=float(max_rips_time),
        max_boundary_time=float(max_boundary_time),
        max_homology_time=float(max_homology_time),
        max_num_points=int(max_num_points),
        max_num_simplices=int(max_num_simplices),
        sum_num_simplices_over_scales=int(sum_num_simplices_over_scales),
    )


def combine_persistence_summaries(
    summaries: Dict[str, PersistenceTimingSummary],
) -> Dict[str, float | int]:
    """
    Flatten several named summaries into one dictionary.

    Example:
        combine_persistence_summaries({
            "piece": piece_summary,
            "overlap": overlap_summary,
        })

    gives keys like:
        piece_sum_total_time
        overlap_sum_total_time
    """
    out: Dict[str, float | int] = {}

    for name, summary in summaries.items():
        out.update(summary.as_dict(prefix=name))

    # Add a few all-local totals when piece/overlap summaries are present.
    if "piece" in summaries and "overlap" in summaries:
        piece = summaries["piece"]
        overlap = summaries["overlap"]

        out.update(
            {
                "local_num_results": piece.num_results + overlap.num_results,
                "local_sum_total_time": piece.sum_total_time + overlap.sum_total_time,
                "local_sum_scales_time": piece.sum_scales_time + overlap.sum_scales_time,
                "local_sum_maps_time": piece.sum_maps_time + overlap.sum_maps_time,
                "local_sum_rips_time": piece.sum_rips_time + overlap.sum_rips_time,
                "local_sum_boundary_time": piece.sum_boundary_time + overlap.sum_boundary_time,
                "local_sum_homology_time": piece.sum_homology_time + overlap.sum_homology_time,
                "local_max_total_time": max(piece.max_total_time, overlap.max_total_time),
                "local_max_num_points": max(piece.max_num_points, overlap.max_num_points),
                "local_max_num_simplices": max(piece.max_num_simplices, overlap.max_num_simplices),
                "local_sum_num_simplices_over_scales": (
                    piece.sum_num_simplices_over_scales
                    + overlap.sum_num_simplices_over_scales
                ),
            }
        )

    return out
