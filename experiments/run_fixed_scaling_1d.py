"""
Initial scaling tests of fixed-epsilon 1d MV computations.

Can be run with --quick for standard params, of can be parameterized with the following:
  -- generators: <synthetic geometry / topology names>
  -- n-values: space sep. number of points <500 1000 2000>
  -- d-values: space sep. dimensions <5 10 20>
  -- workers: space sep. number of workers <1 2 4>
  -- runner: keep to threaded
  -- output: optional results path <results/scaling_fixed_1d.csv>

Still no persistence yet, only fixed epsilon values.
"""
from __future__ import annotations

import argparse
import csv
import threading
import traceback
from pathlib import Path
from time import perf_counter
from typing import Any

from experiments.globs import apply_thread_env, thread_env_snapshot
apply_thread_env(override=False)

import numpy as np

from src.covers.projection import CoordinateProjection, PCAProjection, RandomProjection
from src.data.pointcloud import PointCloud
from src.data.synthetic import make_cloud
from src.metrics.stats import current_memory_mb
from src.pipeline.fixed_scale_1d import run_fixed_scale_1d_mv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fixed-scale 1D Mayer-Vietoris scaling experiments."
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results/scaling_fixed_1d.csv",
        help="Output CSV path.",
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small quick experiment grid.",
    )

    parser.add_argument(
        "--generators",
        nargs="+",
        default=["circle", "gaussian", "clustered_gaussian"],
        help="Synthetic generator names from src.experiments.synthetic.",
    )

    parser.add_argument(
        "--n-values",
        nargs="+",
        type=int,
        default=[500, 1000, 2000],
        help="Point counts.",
    )

    parser.add_argument(
        "--d-values",
        nargs="+",
        type=int,
        default=[2, 16],
        help="Ambient dimensions.",
    )

    parser.add_argument(
        "--workers",
        nargs="+",
        type=int,
        default=[1, 2, 4],
        help="Worker counts.",
    )

    parser.add_argument(
        "--runner",
        choices=["serial", "threaded", "process"],
        default="threaded",
        help="Local task runner.",
    )

    parser.add_argument(
        "--projection",
        choices=["coordinate", "pca", "random"],
        default="pca",
        help="Projection/filter used to build the interval cover.",
    )

    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.25,
        help="Rips scale and cover overlap scale.",
    )

    parser.add_argument(
        "--width-multiplier",
        type=float,
        default=4.0,
        help="Interval width as width_multiplier * epsilon. Must be > 2.",
    )

    parser.add_argument(
        "--max-homology-dim",
        type=int,
        default=1,
        help="Maximum homology dimension to compute.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed.",
    )

    parser.add_argument(
        "--compare-direct-max-n",
        type=int,
        default=1000,
        help=(
            "Compute direct global homology only when n <= this value. "
            "Use 0 to disable direct comparison."
        ),
    )

    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop at the first failed run instead of recording the error.",
    )

    parser.add_argument(
        "--override-thread-env",
        action="store_true",
        help="Override existing BLAS/OpenMP thread env vars using experiments/globs.py.",
    )

    parser.add_argument(
        "--no-thread-env",
        action="store_true",
        help="Do not apply experiments/globs.py thread env controls.",
    )

    return parser.parse_args()


def make_projection(kind: str, d: int, seed: int):
    if kind == "coordinate":
        return CoordinateProjection(j=0)

    if kind == "pca":
        return PCAProjection(component=0)

    if kind == "random":
        rng = np.random.default_rng(seed)
        return RandomProjection(vector=rng.normal(size=d))

    raise ValueError(f"Unknown projection kind: {kind}")


def generator_kwargs(name: str) -> dict[str, Any]:
    """
    Conservative default kwargs for generators that benefit from them.

    Keep these simple. Experiments should be reproducible and not over-tuned.
    """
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

    if name == "anisotropic_mixture_gaussian":
        return {
            "n_clusters": 4,
            "cluster_std": 0.5,
            "center_scale": 4.0,
            "anisotropy": 5.0,
        }

    if name == "clustered_sphere":
        return {"n_clusters": 4, "cluster_std": 0.15}

    if name == "low_rank_plus_noise":
        return {"rank": min(8, 64), "signal_scale": 1.0, "noise_scale": 0.1}

    if name == "heavy_tailed":
        return {"deg_free": 3.0, "scale": 1.0}

    return {}


def flatten_betti(prefix: str, betti: dict[int, int] | None, max_dim: int) -> dict[str, Any]:
    out: dict[str, Any] = {}

    for k in range(max_dim + 1):
        out[f"{prefix}_beta_{k}"] = "" if betti is None else betti.get(k, "")

    return out


def local_summary_fields(local_summary: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "num_tasks",
        "num_piece_tasks",
        "num_overlap_tasks",

        "total_local_simplices",
        "max_local_simplices",
        "max_local_points",
        "total_boundary_nnz",

        "total_piece_points",
        "max_piece_points_local",
        "mean_piece_points_local",
        "total_overlap_points",
        "max_overlap_points_local",
        "mean_overlap_points_local",

        "total_piece_simplices",
        "max_piece_simplices",
        "mean_piece_simplices",
        "total_overlap_simplices",
        "max_overlap_simplices",
        "mean_overlap_simplices",

        "sum_local_wall_time",
        "sum_local_rips_time",
        "sum_local_boundary_time",
        "sum_local_homology_time",

        "max_local_wall_time",
        "max_local_rips_time",
        "max_local_boundary_time",
        "max_local_homology_time",

        "sum_basis_time_dim_0",
        "sum_basis_time_dim_1",
        "sum_basis_time_dim_2",
        "max_basis_time_dim_0",
        "max_basis_time_dim_1",
        "max_basis_time_dim_2",
    ]

    return {key: local_summary.get(key, "") for key in keys}


def run_one(
    *,
    generator: str,
    n: int,
    d: int,
    worker_count: int,
    args: argparse.Namespace,
    run_seed: int,
) -> dict[str, Any]:
    width = args.width_multiplier * args.epsilon

    row: dict[str, Any] = {
        "generator": generator,
        "n": n,
        "d": d,
        "epsilon": args.epsilon,
        "width": width,
        "width_multiplier": args.width_multiplier,
        "max_homology_dim": args.max_homology_dim,
        "runner": args.runner,
        "workers": worker_count,
        "projection": args.projection,
        "seed": run_seed,
        "success": False,
        "error": "",
    }

    memory_before = current_memory_mb()
    start = perf_counter()

    X = make_cloud(
        generator,
        n_pts=n,
        emb_dim=d,
        seed=run_seed,
        **generator_kwargs(generator),
    )

    cloud = PointCloud(X)
    projection = make_projection(args.projection, d=d, seed=run_seed + 17)

    compare_direct = (
        args.compare_direct_max_n > 0
        and n <= args.compare_direct_max_n
    )

    runner = args.runner
    max_workers = None

    if runner in ["threaded", "process"]:
        max_workers = worker_count

    if runner == "serial":
        # Make serial rows easier to interpret.
        max_workers = None

    result = run_fixed_scale_1d_mv(
        cloud,
        projection=projection,
        epsilon=args.epsilon,
        width=width,
        max_homology_dim=args.max_homology_dim,
        runner=runner,
        max_workers=max_workers,
        compare_direct=compare_direct,
        require_path_nerve=True,
    )

    memory_after = current_memory_mb()
    total_wall = perf_counter() - start

    mv_betti = result.mv_betti()
    direct_betti = result.direct_betti()

    row.update(
        {
            "success": True,
            "num_pieces": result.cover_stats.num_pieces,
            "num_overlaps": result.cover_stats.num_overlaps,
            "min_piece_size": result.cover_stats.min_piece_size,
            "max_piece_size": result.cover_stats.max_piece_size,
            "mean_piece_size": result.cover_stats.mean_piece_size,
            "min_overlap_size": result.cover_stats.min_overlap_size,
            "max_overlap_size": result.cover_stats.max_overlap_size,
            "mean_overlap_size": result.cover_stats.mean_overlap_size,
            "wall_time_cover": result.wall_time_cover,
            "wall_time_local": result.wall_time_local,
            "wall_time_assembly": result.wall_time_assembly,
            "wall_time_pipeline_total": result.wall_time_total,
            "wall_time_experiment_total": total_wall,
            "wall_time_direct": "" if result.direct is None else result.direct.wall_time,
            "memory_before_mb": "" if memory_before is None else memory_before,
            "memory_after_mb": "" if memory_after is None else memory_after,
            "memory_delta_mb": (
                ""
                if memory_before is None or memory_after is None
                else memory_after - memory_before
            ),
            "direct_compared": direct_betti is not None,
            "direct_matches_mv": (
                ""
                if direct_betti is None
                else direct_betti == mv_betti
            ),
        }
    )

    row.update(flatten_betti("mv", mv_betti, args.max_homology_dim))
    row.update(flatten_betti("direct", direct_betti, args.max_homology_dim))
    row.update(local_summary_fields(result.local_summary))
    row.update({
        "thread_env": repr(thread_env_snapshot()),
    })

    return row


def fieldnames(max_homology_dim: int) -> list[str]:
    names = [
        "generator",
        "n",
        "d",
        "epsilon",
        "width",
        "width_multiplier",
        "max_homology_dim",
        "runner",
        "workers",
        "projection",
        "seed",
        "success",
        "error",
        "num_pieces",
        "num_overlaps",
        "min_piece_size",
        "max_piece_size",
        "mean_piece_size",
        "min_overlap_size",
        "max_overlap_size",
        "mean_overlap_size",
        "num_tasks",
        "num_piece_tasks",
        "num_overlap_tasks",
        "total_local_simplices",
        "max_local_simplices",
        "max_local_points",
        "total_boundary_nnz",
        "total_piece_points",
        "max_piece_points_local",
        "mean_piece_points_local",
        "total_overlap_points",
        "max_overlap_points_local",
        "mean_overlap_points_local",
        "total_piece_simplices",
        "max_piece_simplices",
        "mean_piece_simplices",
        "total_overlap_simplices",
        "max_overlap_simplices",
        "mean_overlap_simplices",
        "sum_local_wall_time",
        "sum_local_rips_time",
        "sum_local_boundary_time",
        "sum_local_homology_time",
        "max_local_wall_time",
        "max_local_rips_time",
        "max_local_boundary_time",
        "max_local_homology_time",
        "wall_time_cover",
        "wall_time_local",
        "wall_time_assembly",
        "wall_time_pipeline_total",
        "wall_time_experiment_total",
        "wall_time_direct",
        "memory_before_mb",
        "memory_after_mb",
        "memory_delta_mb",
        "direct_compared",
        "direct_matches_mv",
        "thread_env",
        "sum_basis_time_dim_0",
        "sum_basis_time_dim_1",
        "sum_basis_time_dim_2",
        "max_basis_time_dim_0",
        "max_basis_time_dim_1",
        "max_basis_time_dim_2"
    ]

    for prefix in ["mv", "direct"]:
        for k in range(max_homology_dim + 1):
            names.append(f"{prefix}_beta_{k}")

    return names


def apply_quick_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if args.quick:
        args.generators = ["circle", "gaussian"]
        args.n_values = [200, 500]
        args.d_values = [2, 8]
        args.workers = [2, 4, 6]
        args.compare_direct_max_n = 100
        args.epsilon = 0.3
        args.width_multiplier = 4.0
        args.max_homology_dim = 1

    return args


def main() -> None:
    args = apply_quick_defaults(parse_args())

    if args.width_multiplier <= 2.0:
        raise ValueError(
            "--width-multiplier must be > 2.0 for the current path-nerve 1D assembly."
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    names = fieldnames(args.max_homology_dim)

    total_runs = (
        len(args.generators)
        * len(args.n_values)
        * len(args.d_values)
        * len(args.workers)
    )

    print(f"Writing results to {output}")
    print(f"Total runs: {total_runs}")

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()

        run_idx = 0

        for generator in args.generators:
            for n in args.n_values:
                for d in args.d_values:
                    for worker_count in args.workers:
                        run_idx += 1
                        #run_seed = args.seed + 10_000 * run_idx
                        # Patch: make the seed fair for all runs
                        dataset_seed = (
                            args.seed + 1000000 * args.generators.index(generator)
                            + 1000 * args.n_values.index(n)
                            + 10 * args.d_values.index(d)
                        )
                        run_seed = dataset_seed

                        label = (
                            f"[{run_idx}/{total_runs}] "
                            f"generator={generator}, n={n}, d={d}, "
                            f"workers={worker_count}"
                        )
                        print(label, flush=True)

                        try:
                            row = run_one(
                                generator=generator,
                                n=n,
                                d=d,
                                worker_count=worker_count,
                                args=args,
                                run_seed=run_seed,
                            )

                            print(
                                "  success "
                                f"mv={flatten_betti('mv', None, -1) if False else {k: row.get(f'mv_beta_{k}') for k in range(args.max_homology_dim + 1)}} "
                                f"time={row.get('wall_time_pipeline_total'):.4f}s "
                                f"max_local_simplices={row.get('max_local_simplices')}",
                                flush=True,
                            )

                        except Exception as exc:
                            if args.stop_on_error:
                                raise

                            row = {
                                name: ""
                                for name in names
                            }
                            row.update(
                                {
                                    "generator": generator,
                                    "n": n,
                                    "d": d,
                                    "epsilon": args.epsilon,
                                    "width": args.width_multiplier * args.epsilon,
                                    "width_multiplier": args.width_multiplier,
                                    "max_homology_dim": args.max_homology_dim,
                                    "runner": args.runner,
                                    "workers": worker_count,
                                    "projection": args.projection,
                                    "seed": run_seed,
                                    "success": False,
                                    "error": repr(exc) + "\n" + traceback.format_exc(),
                                }
                            )

                            print(f"  FAILED: {exc!r}", flush=True)

                        writer.writerow(row)
                        f.flush()

    print("Done.")


if __name__ == "__main__":
    main()
