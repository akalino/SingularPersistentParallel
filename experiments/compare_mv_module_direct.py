"""
Compare three approaches on the same synthetic point cloud and epsilon schedule:

1. direct_module:
   Global Rips persistence module.
   This is the baseline target.

2. mv_module:
   Fixed-cover Mayer-Vietoris persistence-module block maps.
   This uses one cover across the full epsilon schedule.

3. mv_betti_curve:
   Old repeated fixed-scale MV Betti curve.
   This may use a changing cover if width = width_multiplier * epsilon.

Run from project root:

    PYTHONPATH=. python experiments/compare_mv_module_direct.py

Outputs:

    results/compare_mv_module_direct.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from itertools import product
from time import perf_counter

import numpy as np
from tqdm import tqdm

from src.data.pointcloud import PointCloud
from src.covers.projection import PCAProjection, CoordinateProjection
from src.data.synthetic import make_cloud
from src.scheduler.epsilon_schedule import schedule_from_knn_range
from src.persistence.direct import run_direct_persistence
from src.pipeline.local_persistence_1d import run_local_persistence_1d
from src.persistence.mv_module import build_mv_module_assembly
from src.pipeline.betti_curve_1d import run_betti_curve_1d_mv
from experiments.config import config_summary, load_config


# ---------------------------------------------------------------------
# Default values. These are overwritten by --config in main().
# ---------------------------------------------------------------------

CONFIG_PATH = "configs/mv_stress_default.json"
CONFIG = load_config(CONFIG_PATH)

OUTPUT = CONFIG["output"]
GENERATORS = list(CONFIG["generators"])
N_VALUES = list(CONFIG["n_values"])
D_VALUES = list(CONFIG["d_values"])
SEED = int(CONFIG["seed"])
MAX_HOMOLOGY_DIM = int(CONFIG["homology"]["max_homology_dim"])

NUM_SCALES = int(CONFIG["scale_schedule"]["num_scales"])
K_MIN = int(CONFIG["scale_schedule"]["k_min"])
Q_MIN = float(CONFIG["scale_schedule"]["q_min"])
K_MAX = int(CONFIG["scale_schedule"]["k_max"])
Q_MAX = float(CONFIG["scale_schedule"]["q_max"])

PROJECTION_KIND = CONFIG["projection"]["kind"]

WIDTH_MULTIPLIER = float(CONFIG["cover"]["width_multiplier"])
TARGET_NUM_PIECES = CONFIG["cover"].get("target_num_pieces")
MIN_WIDTH_MULTIPLIER = CONFIG["cover"].get("min_width_multiplier")
WARN_IF_RANGE_OVER_EPSILON_BELOW = CONFIG["cover"].get(
    "warn_if_range_over_epsilon_below"
)
FAIL_IF_NUM_PIECES_BELOW = CONFIG["cover"].get("fail_if_num_pieces_below")

RUN_OLD_MV_BETTI_CURVE = bool(CONFIG["runtime"]["run_old_mv_betti_curve"])
OLD_MV_RUNNER = CONFIG["runtime"]["old_mv_runner"]
OLD_MV_WORKERS = CONFIG["runtime"]["old_mv_workers"]

MV_LOCAL_RUNNER = CONFIG["runtime"]["mv_local_runner"]
MV_LOCAL_WORKERS = CONFIG["runtime"]["mv_local_workers"]
RUN_DIRECT_MAX_N = int(CONFIG["runtime"]["run_direct_max_n"] or 0)

GENERATOR_KWARGS = dict(CONFIG.get("generator_kwargs", {}))


def generator_kwargs(name: str) -> dict:
    defaults = {
        "uniform_cube": {"low": -1.0, "high": 1.0},
        "uniform_box": {
            "low": -1.0,
            "high": 1.0,
            "stretch": D_VALUES[0],
            "stretch_dim": 0,
        },
        "circle": {"noise": 0.01},
        "two_circles": {"noise": 0.01, "separation": 3.0},
        "figure_eight": {"noise": 0.01},
        "annulus": {"inner_radius": 0.75, "outer_radius": 1.25},
        "torus": {"noise": 0.01},
        "swiss_roll": {"noise": 0.01},
        "clustered_gaussian": {
            "n_clusters": 4,
            "cluster_std": 0.5,
            "center_scale": 4.0,
        },
    }

    out = dict(defaults.get(name, {}))
    out.update(GENERATOR_KWARGS.get(name, {}))
    return out


def dataset_seed(generator: str, n: int, d: int) -> int:
    return (
        SEED
        + 1_000_000 * GENERATORS.index(generator)
        + 1_000 * N_VALUES.index(n)
        + 10 * D_VALUES.index(d)
    )


def largest_range_coordinate(x: np.ndarray) -> int:
    ranges = np.max(x, axis=0) - np.min(x, axis=0)
    return int(np.argmax(ranges))


def _safe_ratio(numerator: float, denominator: float):
    if denominator == 0:
        return ""
    return float(numerator / denominator)


def cover_feasibility_diagnostics(
    *,
    projection_range: float,
    max_epsilon: float,
    target_num_pieces,
    min_width_multiplier,
) -> dict:
    range_over_eps = _safe_ratio(projection_range, max_epsilon)

    if min_width_multiplier is None or max_epsilon == 0:
        min_step = ""
        min_step_over_range = ""
        required_for_one_step = ""
        required_for_target = ""
    else:
        min_step = float((float(min_width_multiplier) - 1.0) * max_epsilon)
        min_step_over_range = _safe_ratio(min_step, projection_range)
        required_for_one_step = float(float(min_width_multiplier) - 1.0)
        if target_num_pieces is None or int(target_num_pieces) <= 1:
            required_for_target = required_for_one_step
        else:
            required_for_target = float(
                (int(target_num_pieces) - 1)
                * (float(min_width_multiplier) - 1.0)
            )

    return {
        "projection_range": float(projection_range),
        "max_epsilon": float(max_epsilon),
        "range_over_max_epsilon": range_over_eps,
        "cover_min_step": min_step,
        "cover_min_step_over_range": min_step_over_range,
        "cover_required_range_over_epsilon_for_two_pieces": required_for_one_step,
        "cover_required_range_over_epsilon_for_target": required_for_target,
    }


def summarize_cover_cells(cells: list[np.ndarray], prefix: str) -> dict:
    sizes = np.asarray([len(cell) for cell in cells], dtype=float)

    if len(sizes) == 0:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_nonempty_count": 0,
            f"{prefix}_empty_count": 0,
            f"{prefix}_min_points": "",
            f"{prefix}_mean_points": "",
            f"{prefix}_max_points": "",
            f"{prefix}_max_over_mean_points": "",
        }

    nonempty = sizes[sizes > 0]
    if len(nonempty) == 0:
        min_points = mean_points = max_points = max_over_mean = ""
    else:
        min_points = int(np.min(nonempty))
        mean_points = float(np.mean(nonempty))
        max_points = int(np.max(nonempty))
        max_over_mean = _safe_ratio(max_points, mean_points)

    return {
        f"{prefix}_count": int(len(sizes)),
        f"{prefix}_nonempty_count": int(len(nonempty)),
        f"{prefix}_empty_count": int(len(sizes) - len(nonempty)),
        f"{prefix}_min_points": min_points,
        f"{prefix}_mean_points": mean_points,
        f"{prefix}_max_points": max_points,
        f"{prefix}_max_over_mean_points": max_over_mean,
    }


def apply_config(config: dict) -> None:
    global CONFIG, OUTPUT, GENERATORS, N_VALUES, D_VALUES, SEED
    global MAX_HOMOLOGY_DIM, NUM_SCALES, K_MIN, Q_MIN, K_MAX, Q_MAX
    global PROJECTION_KIND, WIDTH_MULTIPLIER, TARGET_NUM_PIECES
    global MIN_WIDTH_MULTIPLIER, WARN_IF_RANGE_OVER_EPSILON_BELOW
    global FAIL_IF_NUM_PIECES_BELOW, RUN_OLD_MV_BETTI_CURVE
    global OLD_MV_RUNNER, OLD_MV_WORKERS, MV_LOCAL_RUNNER
    global MV_LOCAL_WORKERS, RUN_DIRECT_MAX_N, GENERATOR_KWARGS

    CONFIG = config
    OUTPUT = config["output"]
    GENERATORS = list(config["generators"])
    N_VALUES = list(config["n_values"])
    D_VALUES = list(config["d_values"])
    SEED = int(config["seed"])
    MAX_HOMOLOGY_DIM = int(config["homology"]["max_homology_dim"])

    scale = config["scale_schedule"]
    NUM_SCALES = int(scale["num_scales"])
    K_MIN = int(scale["k_min"])
    Q_MIN = float(scale["q_min"])
    K_MAX = int(scale["k_max"])
    Q_MAX = float(scale["q_max"])

    PROJECTION_KIND = config["projection"]["kind"]

    cover = config["cover"]
    WIDTH_MULTIPLIER = float(cover["width_multiplier"])
    TARGET_NUM_PIECES = cover.get("target_num_pieces")
    MIN_WIDTH_MULTIPLIER = cover.get("min_width_multiplier")
    WARN_IF_RANGE_OVER_EPSILON_BELOW = cover.get(
        "warn_if_range_over_epsilon_below"
    )
    FAIL_IF_NUM_PIECES_BELOW = cover.get("fail_if_num_pieces_below")

    runtime = config["runtime"]
    RUN_OLD_MV_BETTI_CURVE = bool(runtime["run_old_mv_betti_curve"])
    OLD_MV_RUNNER = runtime["old_mv_runner"]
    OLD_MV_WORKERS = runtime["old_mv_workers"]
    MV_LOCAL_RUNNER = runtime["mv_local_runner"]
    MV_LOCAL_WORKERS = runtime["mv_local_workers"]
    RUN_DIRECT_MAX_N = int(runtime["run_direct_max_n"] or 0)

    GENERATOR_KWARGS = dict(config.get("generator_kwargs", {}))


def make_projection(kind: str, x: np.ndarray | None = None):
    if kind == "pca":
        return PCAProjection(component=0)

    if kind == "coordinate":
        return CoordinateProjection(j=0)

    if kind == "largest_range_coordinate":
        if x is None:
            raise ValueError("X is required for largest_range_coordinate projection.")
        return CoordinateProjection(j=largest_range_coordinate(x))

    raise ValueError(f"Unknown projection kind: {kind!r}")


def local_result_lists(local_result):
    pieces = [
        local_result.piece_results[task.task_id]
        for task in local_result.piece_tasks
    ]

    overlaps = [
        local_result.overlap_results[task.task_id]
        for task in local_result.overlap_tasks
    ]

    return pieces, overlaps


def print_slowest_local_tasks(local, top=10):
    rows = []

    for task in local.piece_tasks:
        result = local.piece_results[task.task_id]
        rows.append(
            {
                "task_id": task.task_id,
                "kind": task.kind,
                "n": len(task.indices),
                "total": result.wall_time_total,
                "scales": result.wall_time_scales,
                "maps": result.wall_time_maps,
                "max_simplices": max(
                    sum(len(v) for v in scale.rips.simplices.values())
                    for scale in result.scale_data
                ),
                "sum_homology": sum(
                    scale.wall_time_homology
                    for scale in result.scale_data
                ),
            }
        )

    for task in local.overlap_tasks:
        result = local.overlap_results[task.task_id]
        rows.append(
            {
                "task_id": task.task_id,
                "kind": task.kind,
                "n": len(task.indices),
                "total": result.wall_time_total,
                "scales": result.wall_time_scales,
                "maps": result.wall_time_maps,
                "max_simplices": max(
                    sum(len(v) for v in scale.rips.simplices.values())
                    for scale in result.scale_data
                ),
                "sum_homology": sum(
                    scale.wall_time_homology
                    for scale in result.scale_data
                ),
            }
        )

    rows = sorted(rows, key=lambda r: r["total"], reverse=True)

    print("\nSlowest local persistence tasks:")
    for row in rows[:top]:
        print(
            f"  {row['task_id']:>10s} "
            f"{row['kind']:>7s} "
            f"n={row['n']:5d} "
            f"total={row['total']:8.3f}s "
            f"homology={row['sum_homology']:8.3f}s "
            f"maps={row['maps']:8.3f}s "
            f"max_simplices={row['max_simplices']:8d}",
            flush=True,
        )



def run_one(generator: str, n: int, d: int) -> list[dict]:
    seed = dataset_seed(generator, n, d)

    X = make_cloud(
        generator,
        n_pts=n,
        emb_dim=d,
        seed=seed,
        **generator_kwargs(generator),
    )

    cloud = PointCloud(X)

    schedule = schedule_from_knn_range(
        X,
        k_min=K_MIN,
        q_min=Q_MIN,
        k_max=K_MAX,
        q_max=Q_MAX,
        num=NUM_SCALES,
    )

    projection = make_projection(PROJECTION_KIND, X)
    values = projection.values(cloud)
    projection_range = float(np.max(values) - np.min(values))
    max_epsilon = float(np.max(schedule.epsilons))
    cover_diag = cover_feasibility_diagnostics(
        projection_range=projection_range,
        max_epsilon=max_epsilon,
        target_num_pieces=TARGET_NUM_PIECES,
        min_width_multiplier=MIN_WIDTH_MULTIPLIER,
    )

    print(
        f"[COVER DIAG] projection_range={projection_range:.4f}, "
        f"max_epsilon={max_epsilon:.4f}, "
        f"range/max_epsilon={cover_diag['range_over_max_epsilon']:.4f}, "
        f"target_required={cover_diag['cover_required_range_over_epsilon_for_target']}",
        flush=True,
    )

    warn_threshold = WARN_IF_RANGE_OVER_EPSILON_BELOW
    if (
        warn_threshold is not None
        and cover_diag["range_over_max_epsilon"] != ""
        and cover_diag["range_over_max_epsilon"] < float(warn_threshold)
    ):
        print(
            "[COVER WARNING] Fixed cover may collapse or produce too few "
            f"pieces: range/max_epsilon="
            f"{cover_diag['range_over_max_epsilon']:.4f} < {warn_threshold}",
            flush=True,
        )

    print(f"[PROJECTION] Ran projection: {PROJECTION_KIND}")

    # print(
    #     f"Running generator={generator}, n={n}, d={d}, "
    #     f"eps=[{schedule.min:.4g}, {schedule.max:.4g}], scales={len(schedule)}"
    # )

    # ------------------------------------------------------------------
    # 1. Direct global persistence module.
    # ------------------------------------------------------------------
    skip_direct = RUN_DIRECT_MAX_N <= 0 or n > RUN_DIRECT_MAX_N
    if not skip_direct:
        t0 = perf_counter()
        direct = run_direct_persistence(
            cloud,
            schedule=schedule,
            max_homology_dim=MAX_HOMOLOGY_DIM,
        )
        direct_time_outer = perf_counter() - t0
        print(f"[DIRECT] Ran direct persistence")
    else:
        print(f"[DIRECT] Skipped direct persistence")

    # ------------------------------------------------------------------
    # 2. Fixed-cover local persistence + module-level MV assembly.
    # ------------------------------------------------------------------
    t0 = perf_counter()
    local = run_local_persistence_1d(
        cloud,
        projection=projection,
        schedule=schedule,
        width=None,
        width_multiplier=WIDTH_MULTIPLIER,
        target_num_pieces=TARGET_NUM_PIECES,
        min_width_multiplier=MIN_WIDTH_MULTIPLIER,
        max_homology_dim=MAX_HOMOLOGY_DIM,
        require_path_nerve=True,
        runner=MV_LOCAL_RUNNER,
        max_workers=MV_LOCAL_WORKERS
    )
    cover_cell_stats = {}
    cover_cell_stats.update(summarize_cover_cells(local.pieces, "piece"))
    cover_cell_stats.update(summarize_cover_cells(local.overlaps, "overlap"))

    actual_nonempty_pieces = cover_cell_stats["piece_nonempty_count"]
    if (
        FAIL_IF_NUM_PIECES_BELOW is not None
        and actual_nonempty_pieces < int(FAIL_IF_NUM_PIECES_BELOW)
    ):
        raise RuntimeError(
            "Cover produced too few nonempty pieces: "
            f"{actual_nonempty_pieces} < {FAIL_IF_NUM_PIECES_BELOW}. "
            "Adjust scale/projection/cover config or disable this guardrail."
        )

    if actual_nonempty_pieces <= 1:
        print(
            "[COVER WARNING] Cover has one or fewer nonempty pieces; "
            "local persistence is effectively serial.",
            flush=True,
        )

    print_slowest_local_tasks(local, top=10)

    local_time_outer = perf_counter() - t0

    pieces, overlaps = local_result_lists(local)

    t0 = perf_counter()
    mv_module = build_mv_module_assembly(
        pieces=pieces,
        overlaps=overlaps,
        max_homology_dim=MAX_HOMOLOGY_DIM,
        check_naturality=False,
    )
    mv_module_assembly_time = perf_counter() - t0

    mv_module_total_time = local_time_outer + mv_module_assembly_time

    # ------------------------------------------------------------------
    # 3. Optional old repeated fixed-scale MV Betti curve.
    # ------------------------------------------------------------------
    old_mv = None
    old_mv_time_outer = ""

    if RUN_OLD_MV_BETTI_CURVE:
        t0 = perf_counter()
        old_mv = run_betti_curve_1d_mv(
            cloud,
            projection=projection,
            schedule=schedule,
            width_multiplier=WIDTH_MULTIPLIER,
            max_homology_dim=MAX_HOMOLOGY_DIM,
            runner=OLD_MV_RUNNER,
            max_workers=OLD_MV_WORKERS,
            compare_direct=False,
            require_path_nerve=True,
        )
        old_mv_time_outer = perf_counter() - t0
        print(f"[OLD_MV] Ran old mv persistence Betti curve]")
    else:
        print(f"[OLD_MV] Skipped old mv persistence Betti curve]")

    # print(
    #     f"  direct={direct.wall_time_total:.4f}s "
    #     f"(maps={direct.wall_time_maps:.4f}s), "
    #     f"mv_module={mv_module_total_time:.4f}s "
    #     f"(local={local.wall_time_total:.4f}s, assembly={mv_module_assembly_time:.4f}s)"
    #     + (
    #         f", old_mv={old_mv.wall_time_total:.4f}s"
    #         if old_mv is not None
    #         else ""
    #     )
    # )

    rows = []

    for i, eps in enumerate(schedule.epsilons):
        row = {
            "generator": generator,
            "n": n,
            "d": d,
            "seed": seed,
            "projection": PROJECTION_KIND,
            "scale_index": i,
            "epsilon": float(eps),

            "config_path": CONFIG_PATH,
            "scale_k_min": K_MIN,
            "scale_q_min": Q_MIN,
            "scale_k_max": K_MAX,
            "scale_q_max": Q_MAX,

            **cover_diag,
            **cover_cell_stats,

            "num_scales": len(schedule),
            "width_multiplier": WIDTH_MULTIPLIER,
            "fixed_cover_width": local.width,
            "target_num_pieces": TARGET_NUM_PIECES,
            "min_width_multiplier": MIN_WIDTH_MULTIPLIER,
            "num_pieces": len(local.pieces),
            "num_overlaps": len(local.overlaps),

            # "direct_time": direct.wall_time_total,
            # "direct_time_outer": direct_time_outer,
            # "direct_scales_time": direct.wall_time_scales,
            # "direct_maps_time": direct.wall_time_maps,

            "mv_module_time": mv_module_total_time,
            "mv_local_time": local.wall_time_total,
            "mv_local_time_outer": local_time_outer,
            "mv_module_assembly_time": mv_module_assembly_time,
            "mv_cover_time": local.wall_time_cover,
            "mv_piece_persistence_time": local.wall_time_pieces,
            "mv_overlap_persistence_time": local.wall_time_overlaps,
            "mv_local_runner": MV_LOCAL_RUNNER,
            "mv_local_workers": MV_LOCAL_WORKERS,
            # "direct_time": direct.wall_time_total,

            "old_mv_time": "" if old_mv is None else old_mv.wall_time_total,
            "old_mv_time_outer": old_mv_time_outer,
            "local_parallelism_ceiling": (
                local.local_summary["local_sum_total_time"]
                / local.local_summary["local_max_total_time"]
                if local.local_summary["local_max_total_time"] > 0
                else ""
            ),
            "local_wall_efficiency": (
                local.local_summary["local_sum_total_time"] / local.wall_time_total
                if local.wall_time_total > 0
                else ""
            ),
        }
        if local.width_choice is not None:
            row.update(local.width_choice.as_dict())

        for key, value in local.local_summary.items():
            row[key] = value

        for k in range(MAX_HOMOLOGY_DIM + 1):
            # direct_beta = int(direct.beta_curve(k)[i])
            mv_module_beta = int(mv_module.beta_curve(k)[i])

            # row[f"direct_beta_{k}"] = direct_beta
            # row[f"mv_module_beta_{k}"] = mv_module_beta
            # row[f"mv_module_matches_direct_beta_{k}"] = direct_beta == mv_module_beta

            # if i < len(schedule.epsilons) - 1:
            #     row[f"direct_rank_{k}_to_next"] = int(direct.rank_curve(k)[i])
            # else:
            #     row[f"direct_rank_{k}_to_next"] = ""
            #
            # if old_mv is not None:
            #     old_beta = int(old_mv.beta(k)[i])
            #     row[f"old_mv_beta_{k}"] = old_beta
            #     row[f"old_mv_matches_direct_beta_{k}"] = old_beta == direct_beta
            #     row[f"old_mv_matches_mv_module_beta_{k}"] = old_beta == mv_module_beta
            # else:
            #     row[f"old_mv_beta_{k}"] = ""
            #     row[f"old_mv_matches_direct_beta_{k}"] = ""
            #     row[f"old_mv_matches_mv_module_beta_{k}"] = ""

        rows.append(row)

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare direct persistence with fixed-cover MV module runs."
    )
    parser.add_argument(
        "--config",
        default=CONFIG_PATH,
        help="Path to JSON experiment config.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional CSV output override.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the fully resolved config before running.",
    )
    return parser.parse_args()


def main() -> None:
    global CONFIG_PATH, OUTPUT

    args = parse_args()
    CONFIG_PATH = args.config
    config = load_config(CONFIG_PATH)
    if args.output is not None:
        config["output"] = args.output
    apply_config(config)

    output = Path(OUTPUT)
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"[CONFIG] {CONFIG_PATH}")
    print(f"[CONFIG] {config_summary(CONFIG)}")
    if args.print_config:
        print(json.dumps(CONFIG, indent=2, sort_keys=True))

    all_rows = []

    for generator, n, d in tqdm(
        product(GENERATORS, N_VALUES, D_VALUES),
        total=len(GENERATORS) * len(N_VALUES) * len(D_VALUES),
        desc="Running sweeps",
    ):
        rows = run_one(generator, n, d)
        all_rows.extend(rows)

    if not all_rows:
        print("No rows produced.")
        return

    fieldnames = []
    seen = set()
    for row in all_rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nWrote {len(all_rows)} rows to {output}")


if __name__ == "__main__":
    main()
