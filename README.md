# SingularPersistentParallel
Experiments using singular PH via MV parallelization

Dry-run calibrated Mayer–Vietoris pipeline for finite point clouds. It is based on the 1D interval-cover construction in Goldfarb’s *Singular Persistent Homology with Geometrically Parallelizable Computation*, with an added calibration step for deciding whether a requested cover resolution is feasible before running persistence.

## Idea

Given a scalar filter \(f:X\to\mathbb{R}\), the pipeline covers the filter image 
by overlapping intervals, computes local persistence on pieces and overlaps, 
assembles Mayer–Vietoris persistence modules, and extracts barcode summaries. 
The dry run estimates whether the requested number of cover intervals is compatible 
with the filter range and maximum persistence scale. This addresses the practical 
failure mode where the cover collapses to one large local computation or produces 
highly imbalanced tasks.

## Current experiment

The main experiment performs:

1. synthetic point-cloud generation,
2. dry-run cover calibration,
3. local persistence on pieces and overlaps,
4. Mayer–Vietoris module assembly,
5. barcode extraction,
6. timing and cover-diagnostic reporting.

The initial results compare low-rank-plus-noise clouds with stretched uniform boxes. 
The low-rank examples fail the requested 16-piece cover feasibility test and are 
coarsened to two or three assembled pieces, while the stretched boxes generally retain 
the requested 16-piece cover. The timing results show that useful local parallelism 
appears when the calibrated cover supplies enough feasible local tasks. 

## Example run

```bash
PYTHONPATH=. python experiments/run_mv_barcode_sweep.py \
  --generators low_rank_plus_noise uniform_box \
  --n-values 100 500 \
  --d-values 64 128 \
  --projection-kinds largest_range_coordinate pca \
  --desired-num-pieces 16 \
  --minimum-num-pieces 3 \
  --runner process \
  --workers 6 \
  --output results/mv_barcode_sweep_summary.csv \
  --barcode-output results/mv_barcode_sweep_intervals.csv \
  --dry-run-output results/mv_barcode_sweep_dry_run.csv \
  --print-selected
