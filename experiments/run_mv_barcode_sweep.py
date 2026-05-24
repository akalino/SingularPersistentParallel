"""
Dry-run calibrated Mayer--Vietoris barcode sweep.

This experiment is intentionally narrower than the comparison scripts:

1. Generate or load a point cloud.
2. Run a cheap dry-run calibration over projection and scale candidates.
3. Select feasible fixed-cover parameters from that calibration.
4. Run local persistence, MV module assembly, and barcode extraction.
5. Write timing/stage metrics and barcode intervals.

No direct/global baseline and no old fixed-scale MV comparison are computed.

Example:

    PYTHONPATH=. python experiments/run_mv_barcode_sweep.py \
      --generators low_rank_plus_noise uniform_box \
      --n-values 100 500 \
      --d-values 64 128 \
      --projection-kinds pca largest_range_coordinate \
      --desired-num-pieces 16 \
      --minimum-num-pieces 3 \
      --output results/mv_barcode_sweep_summary.csv \
      --barcode-output results/mv_barcode_sweep_intervals.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, asdict
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from tqdm import tqdm

from src.covers.internal_covers import ProjectionIntervalCover
from src.covers.projection import (
    CoordinateProjection,
    PCAProjection,
    RandomProjection,
    FarthestPointDistanceProjection,
    CentroidDistanceProjection,
    MedoidDistanceProjection,
    MeanKNNDistanceProjection,
    KthNeighborDistanceProjection,
)
from src.covers.width import width_from_target_num_pieces
from src.data.pointcloud import PointCloud
from src.data.synthetic import make_cloud
from src.persistence.mv_module import build_mv_module_assembly
from src.pipeline.local_persistence_1d import run_local_persistence_1d
from src.scheduler.epsilon_schedule import schedule_from_knn_range


DEFAULT_GENERATORS = ["low_rank_plus_noise", "uniform_box"]
DEFAULT_N_VALUES = [100, 500]
DEFAULT_D_VALUES = [64, 128]


@dataclass
class DryRunCandidate:
    generator: str
    n: int
    d: int
    seed: int
    projection_kind: str
    projection_detail: str
    k_min: int
    q_min: float
    k_max: int
    q_max: float
    num_scales: int
    eps_min: float
    eps_max: float
    min_width_multiplier: float
    desired_num_pieces: int
    minimum_num_pieces: int
    required_range_over_epsilon_for_desired: float
    projection_range: float
    range_over_max_epsilon: float
    max_feasible_num_pieces: int
    actual_target_num_pieces: int
    target_adjusted: bool
    width: float
    cover_step: float
    estimated_num_pieces: int
    width_reason: str
    feasible_for_desired: bool
    feasible_for_minimum: bool
    piece_count: int
    piece_nonempty_count: int
    piece_empty_count: int
    piece_min_points: int
    piece_mean_points: float
    piece_max_points: int
    piece_max_over_mean_points: float
    overlap_count: int
    overlap_nonempty_count: int
    overlap_empty_count: int
    overlap_min_points: int
    overlap_mean_points: float
    overlap_max_points: int
    overlap_max_over_mean_points: float
    path_piece_count: int
    path_overlap_count: int
    path_uses_all_nonempty_pieces: bool
    valid_for_path_mv: bool
    dry_run_time: float
    selection_score: tuple

    def row(self) -> dict[str, Any]:
        out = asdict(self)
        out.pop("selection_score", None)
        return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--input", type=str, default=None,
                        help="Optional .npy point cloud. If set, synthetic generator sweeps are skipped.")
    parser.add_argument("--input-name", type=str, default="input_cloud",
                        help="Name to use in CSV rows for --input.")

    parser.add_argument("--generators", nargs="+", default=DEFAULT_GENERATORS)
    parser.add_argument("--n-values", type=int, nargs="+", default=DEFAULT_N_VALUES)
    parser.add_argument("--d-values", type=int, nargs="+", default=DEFAULT_D_VALUES)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--max-homology-dim", type=int, default=1)
    parser.add_argument("--num-scales", type=int, default=8)
    parser.add_argument("--k-min", type=int, default=4)
    parser.add_argument("--q-min", type=float, default=0.25)
    parser.add_argument("--k-max-candidates", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--q-max-candidates", type=float, nargs="+", default=[0.50, 0.75, 0.90, 0.95])
    parser.add_argument("--spacing", choices=["linear", "log"], default="linear")

    parser.add_argument("--projection-kinds", nargs="+",
                        default=["pca", "largest_range_coordinate"],
                        choices=[
                            "pca",
                            "coordinate",
                            "largest_range_coordinate",
                            "random",
                            "furthest",
                            "centroid_distance",
                            "medoid_distance",
                            "mean_knn_distance",
                            "kth_neighbor_distance",
                        ])
    parser.add_argument("--desired-num-pieces", type=int, default=16)
    parser.add_argument("--minimum-num-pieces", type=int, default=3)
    parser.add_argument("--min-width-multiplier", type=float, default=2.01)
    parser.add_argument("--width-multiplier", type=float, default=4.0,
                        help="Kept in output metadata; target_num_pieces drives width selection in this script.")

    parser.add_argument("--runner", choices=["serial", "threaded", "process"], default="process")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--check-naturality", action="store_true",
                        help="Enable expensive naturality checks during MV assembly.")

    parser.add_argument("--output", type=str, default="results/mv_barcode_sweep_summary.csv")
    parser.add_argument("--barcode-output", type=str, default="results/mv_barcode_sweep_intervals.csv")
    parser.add_argument("--dry-run-output", type=str, default="results/mv_barcode_sweep_dry_run.csv")
    parser.add_argument("--print-selected", action="store_true")

    return parser.parse_args()


def generator_kwargs(name: str, d: int) -> dict[str, Any]:
    if name == "uniform_cube":
        return {"low": -1.0, "high": 1.0}

    if name == "uniform_box":
        return {
            "low": -1.0,
            "high": 1.0,
            "stretch": float(max(2, d)),
            "stretch_dim": 0,
        }

    if name == "circle":
        return {"noise": 0.01}

    if name == "two_circles":
        return {"noise": 0.01, "separation": 3.0}

    if name == "figure_eight":
        return {"noise": 0.01}

    if name == "annulus":
        return {"inner_radius": 0.75, "outer_radius": 1.25}

    if name == "torus":
        return {"noise": 0.01}

    if name == "swiss_roll":
        return {"noise": 0.01}

    if name == "clustered_gaussian":
        return {"n_clusters": 4, "cluster_std": 0.5, "center_scale": 4.0}

    if name == "low_rank_plus_noise":
        return {"rank": min(8, d), "signal_scale": 1.0, "noise_scale": 0.1}

    if name == "heavy_tailed":
        return {"deg_free": 3.0, "scale": 1.0}

    return {}


def dataset_seed(args: argparse.Namespace, generator: str, n: int, d: int) -> int:
    return (
        int(args.seed)
        + 1_000_000 * args.generators.index(generator)
        + 1_000 * args.n_values.index(n)
        + 10 * args.d_values.index(d)
    )


def largest_range_coordinate(x: np.ndarray) -> int:
    ranges = np.max(x, axis=0) - np.min(x, axis=0)
    return int(np.argmax(ranges))


def make_projection(kind: str, x: np.ndarray, seed: int):
    """
    Return (projection_object, projection_detail) for every supported projection kind.

    The rest of this experiment assumes this exact two-tuple contract in both
    dry-run calibration and the full barcode sweep.
    """
    if kind == "pca":
        return PCAProjection(component=0), "pca_component_0"

    if kind == "coordinate":
        return CoordinateProjection(j=0), "coordinate_0"

    if kind == "largest_range_coordinate":
        j = largest_range_coordinate(x)
        return CoordinateProjection(j=j), f"coordinate_{j}_largest_range"

    if kind == "random":
        rng = np.random.default_rng(seed)
        return RandomProjection(vector=rng.normal(size=x.shape[1])), f"random_seed_{seed}"

    if kind == "furthest":
        rng = np.random.default_rng(seed)
        return (
            FarthestPointDistanceProjection(vector=rng.normal(size=x.shape[1])),
            f"furthest_along_random_seed_{seed}",
        )

    if kind == "centroid_distance":
        return CentroidDistanceProjection(), "centroid_distance"

    if kind == "medoid_distance":
        return MedoidDistanceProjection(), "medoid_distance"

    if kind == "mean_knn_distance":
        return MeanKNNDistanceProjection(k=16), "mean_knn_distance_k16"

    if kind == "kth_neighbor_distance":
        return KthNeighborDistanceProjection(k=16), "kth_neighbor_distance_k16"

    raise ValueError(f"Unknown projection kind: {kind!r}")

def point_count_stats(items: list[np.ndarray]) -> dict[str, float | int]:
    counts = np.asarray([len(x) for x in items], dtype=int)

    if len(counts) == 0:
        return {
            "count": 0,
            "nonempty_count": 0,
            "empty_count": 0,
            "min_points": 0,
            "mean_points": 0.0,
            "max_points": 0,
            "max_over_mean_points": 0.0,
        }

    nonempty = counts[counts > 0]
    mean = float(np.mean(counts)) if len(counts) else 0.0

    return {
        "count": int(len(counts)),
        "nonempty_count": int(len(nonempty)),
        "empty_count": int(np.sum(counts == 0)),
        "min_points": int(np.min(counts)),
        "mean_points": mean,
        "max_points": int(np.max(counts)),
        "max_over_mean_points": float(np.max(counts) / mean) if mean > 0 else 0.0,
    }



def largest_connected_path_component(
    pieces: list[np.ndarray],
    overlaps: list[np.ndarray],
) -> tuple[int, int]:
    """
    Return the largest contiguous path component [start, stop) whose pieces
    are nonempty and whose consecutive overlaps are nonempty.

    The current path-MV assembly expects a connected 1D nerve with exactly
    one overlap between each adjacent pair of retained pieces.  A cover can
    have many nonempty pieces but still fail this condition if an interior
    adjacent overlap is empty.
    """
    if len(pieces) == 0:
        return 0, 0

    best_start = 0
    best_stop = 0
    i = 0

    while i < len(pieces):
        if len(pieces[i]) == 0:
            i += 1
            continue

        start = i
        stop = i + 1

        while (
            stop < len(pieces)
            and len(pieces[stop]) > 0
            and stop - 1 < len(overlaps)
            and len(overlaps[stop - 1]) > 0
        ):
            stop += 1

        if stop - start > best_stop - best_start:
            best_start, best_stop = start, stop

        i = max(stop, i + 1)

    return best_start, best_stop


def estimate_max_feasible_num_pieces(
    projection_range: float,
    max_epsilon: float,
    min_width_multiplier: float,
) -> int:
    if max_epsilon <= 0 or projection_range <= 0:
        return 1

    step_lower_bound = (float(min_width_multiplier) - 1.0) * float(max_epsilon)
    if step_lower_bound <= 0:
        return 1

    return max(1, 1 + int(np.floor(float(projection_range) / step_lower_bound)))


def dry_run_candidates_for_cloud(
    X: np.ndarray,
    *,
    generator: str,
    n: int,
    d: int,
    seed: int,
    args: argparse.Namespace,
) -> list[DryRunCandidate]:
    cloud = PointCloud(X)
    candidates: list[DryRunCandidate] = []

    for projection_kind, k_max, q_max in product(
        args.projection_kinds,
        args.k_max_candidates,
        args.q_max_candidates,
    ):
        if int(k_max) < int(args.k_min):
            continue
        if float(q_max) < float(args.q_min):
            continue

        t0 = perf_counter()

        schedule = schedule_from_knn_range(
            X,
            k_min=args.k_min,
            q_min=args.q_min,
            k_max=int(k_max),
            q_max=float(q_max),
            num=args.num_scales,
            spacing=args.spacing,
        )

        projection, projection_detail = make_projection(projection_kind, X, seed)
        values = projection.values(cloud)
        projection_range = float(np.max(values) - np.min(values))
        eps_max = float(np.max(schedule.epsilons))
        eps_min = float(np.min(schedule.epsilons))
        range_over_eps = projection_range / eps_max if eps_max > 0 else 0.0
        required = (int(args.desired_num_pieces) - 1) * (float(args.min_width_multiplier) - 1.0)
        max_feasible = estimate_max_feasible_num_pieces(
            projection_range,
            eps_max,
            args.min_width_multiplier,
        )

        actual_target = min(int(args.desired_num_pieces), max_feasible)
        actual_target = max(1, actual_target)

        width_choice = width_from_target_num_pieces(
            values,
            max_epsilon=eps_max,
            target_num_pieces=actual_target,
            min_width_multiplier=args.min_width_multiplier,
        )

        cover = ProjectionIntervalCover(
            projection=projection,
            epsilon=eps_max,
            width=width_choice.width,
        )
        pieces, overlaps = cover.cover(cloud)
        piece_stats = point_count_stats(pieces)
        overlap_stats = point_count_stats(overlaps)
        path_start, path_stop = largest_connected_path_component(pieces, overlaps)
        path_piece_count = int(path_stop - path_start)
        path_overlap_count = max(0, path_piece_count - 1)
        path_uses_all_nonempty_pieces = bool(path_piece_count == int(piece_stats["nonempty_count"]))
        valid_for_path_mv = bool(path_piece_count >= int(args.minimum_num_pieces))

        feasible_for_desired = bool(range_over_eps >= required)
        feasible_for_minimum = bool(max_feasible >= int(args.minimum_num_pieces))
        target_adjusted = int(actual_target) != int(args.desired_num_pieces)

        # Prefer candidates that reach the minimum feasible cover resolution,
        # then avoid empty cells because the current path-MV implementation
        # assumes a consecutive nonempty path of pieces/overlaps.  Among those,
        # prefer candidates closest to the desired number of nonempty pieces,
        # then more balanced covers, then larger eps_max values.
        nonempty_piece_gap = abs(piece_stats["nonempty_count"] - int(args.desired_num_pieces))
        imbalance = float(piece_stats["max_over_mean_points"])
        path_gap = abs(path_piece_count - int(args.desired_num_pieces))
        score = (
            1 if valid_for_path_mv else 0,
            int(path_piece_count),
            1 if path_uses_all_nonempty_pieces else 0,
            -int(path_gap),
            -int(overlap_stats["empty_count"]),
            -int(piece_stats["empty_count"]),
            -float(imbalance),
            float(eps_max),
        )

        dry_time = perf_counter() - t0

        candidates.append(
            DryRunCandidate(
                generator=generator,
                n=int(n),
                d=int(d),
                seed=int(seed),
                projection_kind=str(projection_kind),
                projection_detail=str(projection_detail),
                k_min=int(args.k_min),
                q_min=float(args.q_min),
                k_max=int(k_max),
                q_max=float(q_max),
                num_scales=int(args.num_scales),
                eps_min=float(eps_min),
                eps_max=float(eps_max),
                min_width_multiplier=float(args.min_width_multiplier),
                desired_num_pieces=int(args.desired_num_pieces),
                minimum_num_pieces=int(args.minimum_num_pieces),
                required_range_over_epsilon_for_desired=float(required),
                projection_range=float(projection_range),
                range_over_max_epsilon=float(range_over_eps),
                max_feasible_num_pieces=int(max_feasible),
                actual_target_num_pieces=int(actual_target),
                target_adjusted=bool(target_adjusted),
                width=float(width_choice.width),
                cover_step=float(width_choice.step),
                estimated_num_pieces=int(width_choice.estimated_num_pieces),
                width_reason=str(width_choice.reason),
                feasible_for_desired=bool(feasible_for_desired),
                feasible_for_minimum=bool(feasible_for_minimum),
                piece_count=int(piece_stats["count"]),
                piece_nonempty_count=int(piece_stats["nonempty_count"]),
                piece_empty_count=int(piece_stats["empty_count"]),
                piece_min_points=int(piece_stats["min_points"]),
                piece_mean_points=float(piece_stats["mean_points"]),
                piece_max_points=int(piece_stats["max_points"]),
                piece_max_over_mean_points=float(piece_stats["max_over_mean_points"]),
                overlap_count=int(overlap_stats["count"]),
                overlap_nonempty_count=int(overlap_stats["nonempty_count"]),
                overlap_empty_count=int(overlap_stats["empty_count"]),
                overlap_min_points=int(overlap_stats["min_points"]),
                overlap_mean_points=float(overlap_stats["mean_points"]),
                overlap_max_points=int(overlap_stats["max_points"]),
                overlap_max_over_mean_points=float(overlap_stats["max_over_mean_points"]),
                path_piece_count=int(path_piece_count),
                path_overlap_count=int(path_overlap_count),
                path_uses_all_nonempty_pieces=bool(path_uses_all_nonempty_pieces),
                valid_for_path_mv=bool(valid_for_path_mv),
                dry_run_time=float(dry_time),
                selection_score=score,
            )
        )

    return candidates


def select_candidate(candidates: list[DryRunCandidate]) -> DryRunCandidate:
    if not candidates:
        raise ValueError("No dry-run candidates were produced.")
    return max(candidates, key=lambda c: c.selection_score)


def local_result_lists(local) -> tuple[list[Any], list[Any]]:
    """
    Return a connected path subcover suitable for the current MV assembly.

    Empty adjacent overlaps disconnect the 1D nerve.  The assembly code expects
    overlaps[i] = pieces[i] cap pieces[i+1], so we retain the largest connected
    contiguous block of nonempty pieces with nonempty intervening overlaps.
    """
    start, stop = largest_connected_path_component(local.pieces, local.overlaps)
    if stop <= start:
        raise ValueError("No nonempty path component was available for MV assembly.")

    pieces = []
    for i in range(start, stop):
        task_id = f"piece_{i}"
        if task_id not in local.piece_results:
            raise ValueError(f"Missing local persistence result for {task_id}.")
        pieces.append(local.piece_results[task_id])

    overlaps = []
    for i in range(start, stop - 1):
        task_id = f"overlap_{i}"
        if task_id not in local.overlap_results:
            raise ValueError(f"Missing local persistence result for {task_id}.")
        overlaps.append(local.overlap_results[task_id])

    return pieces, overlaps


def barcode_summary(barcode) -> dict[str, float | int]:
    total = 0
    essential = 0
    finite = 0
    finite_lifetimes = []

    for interval in barcode.intervals:
        mult = int(interval.multiplicity)
        total += mult
        if interval.essential:
            essential += mult
        else:
            finite += mult
            finite_lifetimes.extend([float(interval.death - interval.birth)] * mult)

    if finite_lifetimes:
        arr = np.asarray(finite_lifetimes, dtype=float)
        max_lifetime = float(np.max(arr))
        mean_lifetime = float(np.mean(arr))
        total_persistence = float(np.sum(arr))
    else:
        max_lifetime = 0.0
        mean_lifetime = 0.0
        total_persistence = 0.0

    return {
        "num_intervals": int(total),
        "num_finite_intervals": int(finite),
        "num_essential_intervals": int(essential),
        "max_finite_lifetime": max_lifetime,
        "mean_finite_lifetime": mean_lifetime,
        "total_finite_persistence": total_persistence,
    }


def run_one_cloud(
    X: np.ndarray,
    *,
    generator: str,
    n: int,
    d: int,
    seed: int,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    total_start = perf_counter()

    dry_start = perf_counter()
    candidates = dry_run_candidates_for_cloud(
        X,
        generator=generator,
        n=n,
        d=d,
        seed=seed,
        args=args,
    )
    selected = select_candidate(candidates)
    dry_total = perf_counter() - dry_start

    if args.print_selected:
        print(
            f"[SELECT] {generator} n={n} d={d}: "
            f"projection={selected.projection_kind} "
            f"k_max={selected.k_max} q_max={selected.q_max} "
            f"eps_max={selected.eps_max:.6g} "
            f"R/eps={selected.range_over_max_epsilon:.3f} "
            f"target={selected.actual_target_num_pieces} "
            f"pieces={selected.piece_nonempty_count}/{selected.piece_count}",
            flush=True,
        )

    schedule_start = perf_counter()
    schedule = schedule_from_knn_range(
        X,
        k_min=selected.k_min,
        q_min=selected.q_min,
        k_max=selected.k_max,
        q_max=selected.q_max,
        num=selected.num_scales,
        spacing=args.spacing,
    )
    schedule_time = perf_counter() - schedule_start

    cloud = PointCloud(X)
    projection, projection_detail = make_projection(selected.projection_kind, X, seed)

    local_start = perf_counter()
    local = run_local_persistence_1d(
        cloud,
        projection=projection,
        schedule=schedule,
        width=None,
        width_multiplier=args.width_multiplier,
        target_num_pieces=selected.actual_target_num_pieces,
        min_width_multiplier=args.min_width_multiplier,
        max_homology_dim=args.max_homology_dim,
        require_path_nerve=True,
        runner=args.runner,
        max_workers=args.workers,
    )
    local_outer_time = perf_counter() - local_start

    pieces, overlaps = local_result_lists(local)

    assembly_start = perf_counter()
    mv = build_mv_module_assembly(
        pieces=pieces,
        overlaps=overlaps,
        max_homology_dim=args.max_homology_dim,
        check_naturality=bool(args.check_naturality),
    )
    assembly_time = perf_counter() - assembly_start

    barcode_start = perf_counter()
    barcodes = mv.barcodes()
    barcode_time = perf_counter() - barcode_start

    total_time = perf_counter() - total_start

    summary: dict[str, Any] = {
        "generator": generator,
        "n": int(n),
        "d": int(d),
        "seed": int(seed),
        "max_homology_dim": int(args.max_homology_dim),
        "num_scales": int(args.num_scales),
        "runner": args.runner,
        "workers": args.workers,
        "check_naturality": bool(args.check_naturality),
        "projection_kind": selected.projection_kind,
        "projection_detail": projection_detail,
        "k_min": selected.k_min,
        "q_min": selected.q_min,
        "k_max": selected.k_max,
        "q_max": selected.q_max,
        "eps_min": float(schedule.min),
        "eps_max": float(schedule.max),
        "desired_num_pieces": selected.desired_num_pieces,
        "minimum_num_pieces": selected.minimum_num_pieces,
        "actual_target_num_pieces": selected.actual_target_num_pieces,
        "target_adjusted": selected.target_adjusted,
        "max_feasible_num_pieces": selected.max_feasible_num_pieces,
        "range_over_max_epsilon": selected.range_over_max_epsilon,
        "required_range_over_epsilon_for_desired": selected.required_range_over_epsilon_for_desired,
        "fixed_cover_width": float(local.width),
        "num_pieces": int(len(local.pieces)),
        "num_piece_tasks": int(len(local.piece_tasks)),
        "num_overlaps": int(len(local.overlaps)),
        "num_overlap_tasks": int(len(local.overlap_tasks)),
        "assembly_num_pieces": int(len(pieces)),
        "assembly_num_overlaps": int(len(overlaps)),
        "selected_path_piece_count": int(selected.path_piece_count),
        "selected_path_overlap_count": int(selected.path_overlap_count),
        "selected_valid_for_path_mv": bool(selected.valid_for_path_mv),
        "dry_run_total_time": float(dry_total),
        "schedule_time": float(schedule_time),
        "cover_time": float(local.wall_time_cover),
        "local_time": float(local.wall_time_total),
        "local_outer_time": float(local_outer_time),
        "module_assembly_time": float(assembly_time),
        "barcode_time": float(barcode_time),
        "total_time": float(total_time),
        "local_parallelism_ceiling": (
            local.local_summary["local_sum_total_time"] / local.local_summary["local_max_total_time"]
            if local.local_summary.get("local_max_total_time", 0) > 0
            else 0.0
        ),
        "local_wall_efficiency": (
            local.local_summary["local_sum_total_time"] / local.wall_time_total
            if local.wall_time_total > 0
            else 0.0
        ),
    }

    if local.width_choice is not None:
        summary.update(local.width_choice.as_dict())

    for key, value in local.local_summary.items():
        summary[key] = value

    for dim, barcode in barcodes.items():
        bsum = barcode_summary(barcode)
        for key, value in bsum.items():
            summary[f"H{dim}_{key}"] = value
        summary[f"H{dim}_betti_curve"] = ";".join(str(int(x)) for x in mv.beta_curve(dim))

    interval_rows: list[dict[str, Any]] = []
    for dim, barcode in barcodes.items():
        for row in barcode.to_rows(expand=False):
            row.update(
                {
                    "generator": generator,
                    "n": int(n),
                    "d": int(d),
                    "seed": int(seed),
                    "projection_kind": selected.projection_kind,
                    "k_max": selected.k_max,
                    "q_max": selected.q_max,
                    "actual_target_num_pieces": selected.actual_target_num_pieces,
                }
            )
            interval_rows.append(row)

    dry_rows = [c.row() for c in candidates]
    selected_marker = {
        (selected.projection_kind, selected.k_max, selected.q_max): True,
    }
    for row in dry_rows:
        row["selected"] = bool(
            selected_marker.get((row["projection_kind"], row["k_max"], row["q_max"]), False)
        )

    return summary, interval_rows, dry_rows


def iter_clouds(args: argparse.Namespace):
    if args.input is not None:
        X = np.load(args.input)
        if X.ndim != 2:
            raise ValueError(f"Expected --input array with shape (n, d), got {X.shape}.")
        yield args.input_name, int(X.shape[0]), int(X.shape[1]), int(args.seed), X
        return

    for generator, n, d in product(args.generators, args.n_values, args.d_values):
        seed = dataset_seed(args, generator, n, d)
        X = make_cloud(
            generator,
            n_pts=int(n),
            emb_dim=int(d),
            seed=int(seed),
            **generator_kwargs(generator, int(d)),
        )
        yield generator, int(n), int(d), int(seed), X


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    summary_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    dry_rows: list[dict[str, Any]] = []

    clouds = list(iter_clouds(args))

    for generator, n, d, seed, X in tqdm(clouds, desc="MV barcode sweeps"):
        summary, intervals, dry = run_one_cloud(
            X,
            generator=generator,
            n=n,
            d=d,
            seed=seed,
            args=args,
        )
        summary_rows.append(summary)
        interval_rows.extend(intervals)
        dry_rows.extend(dry)

        write_csv(args.output, summary_rows)
        write_csv(args.barcode_output, interval_rows)
        write_csv(args.dry_run_output, dry_rows)

    print(f"Wrote {len(summary_rows)} summary rows to {args.output}")
    print(f"Wrote {len(interval_rows)} barcode interval rows to {args.barcode_output}")
    print(f"Wrote {len(dry_rows)} dry-run rows to {args.dry_run_output}")


if __name__ == "__main__":
    main()
