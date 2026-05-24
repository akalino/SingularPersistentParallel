"""
Homology basis construction over F_2.
For a fixed dimension k, compute:
    - Z_k = ker(d_k)
    - B_k = im(d_{k+1})
    - H_k = Z_k / B_k

see @CITATION(ComputationalTopology, p 81)
# TODO: update the citation to align with LibRef

The output gives chain representatives for a basis of H_k. These representatives
are needed later to compute inclusion-induced maps on homology.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from src.algebra import f2
from src.complexes.boundary import BoundaryMatrices


@dataclass
class HomologyBasis:
    """
    container for homology basis
    """
    dim: int
    chain_dim: int
    cycle_basis: np.ndarray
    boundary_basis: np.ndarray
    homology_reps: np.ndarray
    timings: dict[str, float] | None = None

    @property
    def cycle_dim(self) -> int:
        """

        :return: dimension of a cycle basis
        """
        return self.cycle_basis.shape[1]

    @property
    def boundary_dim(self) -> int:
        """

        :return: boundary dimension
        """
        return self.boundary_basis.shape[1]

    @property
    def betti(self) -> int:
        """

        :return: Betti number
        """
        return self.homology_reps.shape[1]


def _zero_matrix(rows: int, cols: int = 0) -> np.ndarray:
    """
    Init the matrix with all zeros.

    :param rows: n rows
    :param cols: n cols
    :return: empty matrix for structure
    """
    return np.zeros((rows, cols), dtype=np.uint8)


def _as_f2(a: np.ndarray) -> np.ndarray:
    """
    F_2 conversion, should be moved to a common utility.

    :param a: np array
    :return: F2 array
    """
    return np.asarray(a, dtype=np.uint8) % 2


def _pivot_columns(a: np.ndarray) -> list[int]:
    """
    Return pivot columns of a matrix over F_2.

    Prefer the local F_2 RREF implementation in src.algebra.f2 because it
    preserves shapes and avoids some galois overhead.
    """
    a = _as_f2(a)

    if a.size == 0:
        return []

    if hasattr(f2, "rref_with_pivots"):
        _, pivots = f2.rref_with_pivots(a)
        return pivots

    if hasattr(f2, "row_reduce"):
        r = f2.row_reduce(a)
        r = _as_f2(r)

        pivots = []
        for i in range(r.shape[0]):
            nz = np.flatnonzero(r[i])
            if len(nz) > 0:
                pivots.append(int(nz[0]))

        return pivots

    # Fallback: slow greedy rank test.
    pivots = []
    current = np.zeros((a.shape[0], 0), dtype=np.uint8)
    current_rank = 0

    for j in range(a.shape[1]):
        candidate = np.column_stack([current, a[:, j]])
        candidate_rank = f2.rank(candidate)

        if candidate_rank > current_rank:
            pivots.append(j)
            current = candidate
            current_rank = candidate_rank

    return pivots


def _independent_columns(a: np.ndarray) -> np.ndarray:
    """
    Return independent columns spanning the column span of a.
    """
    a = _as_f2(a)

    if a.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {a.shape}.")

    if a.shape[1] == 0:
        return _zero_matrix(a.shape[0], 0)

    pivots = _pivot_columns(a)

    if not pivots:
        return _zero_matrix(a.shape[0], 0)

    return a[:, pivots].copy()


def _extend_basis(existing: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """
    Extend an existing independent set of columns using independent candidates.

    Args:
        existing:
            Matrix whose columns are already independent.

        candidates:
            Candidate columns.

    Returns:
        A matrix [existing | selected_candidates] whose columns are independent
        and whose span is span(existing, candidates).
    """
    existing = _as_f2(existing)
    candidates = _as_f2(candidates)

    if existing.shape[0] != candidates.shape[0]:
        raise ValueError("existing and candidates must have the same row count.")

    current = existing.copy()
    current_rank = f2.rank(current)

    selected = []

    for j in range(candidates.shape[1]):
        c = candidates[:, j:j + 1]
        trial = np.hstack([current, c])

        trial_rank = f2.rank(trial)

        if trial_rank > current_rank:
            selected.append(c)
            current = trial
            current_rank = trial_rank

    if not selected:
        return current

    return np.hstack([existing] + selected).astype(np.uint8)


def _quotient_representatives(
    cycle_basis: np.ndarray,
    boundary_basis: np.ndarray,
) -> np.ndarray:
    """
    Choose representatives for Z / B.

    This version avoids repeated rank computations. It works by reducing

        [B | Z]

    once, after first replacing B by an independent basis. Pivot columns coming
    from the Z block are exactly the cycle columns needed to extend B to a basis
    of Z.
    """
    z = _as_f2(cycle_basis)
    b = _independent_columns(boundary_basis)

    if z.ndim != 2 or b.ndim != 2:
        raise ValueError("cycle_basis and boundary_basis must be 2D.")

    if z.shape[0] != b.shape[0]:
        raise ValueError("cycle_basis and boundary_basis row counts differ.")

    if z.shape[1] == 0:
        return _zero_matrix(z.shape[0], 0)

    if b.shape[1] == 0:
        # Then H = Z. Still select independent columns in case Z is redundant.
        return _independent_columns(z)

    combined = np.hstack([b, z])
    pivots = _pivot_columns(combined)

    b_cols = b.shape[1]
    selected_z_cols = [
        pivot - b_cols
        for pivot in pivots
        if pivot >= b_cols
    ]

    if not selected_z_cols:
        h = _zero_matrix(z.shape[0], 0)
    else:
        h = z[:, selected_z_cols].copy()

    # Strict sanity check. This costs a couple of ranks, but only once per basis.
    rank_z = f2.rank(z)
    rank_bh = f2.rank(np.hstack([b, h]))

    if rank_bh != rank_z:
        raise ValueError(
            "Failed to choose quotient representatives spanning Z/B. "
            f"rank(Z)={rank_z}, rank([B|H])={rank_bh}, "
            f"B.shape={b.shape}, H.shape={h.shape}, Z.shape={z.shape}"
        )

    expected_betti = rank_z - f2.rank(b)

    if h.shape[1] != expected_betti:
        raise ValueError(
            "Unexpected number of homology representatives. "
            f"got {h.shape[1]}, expected {expected_betti}, "
            f"B.shape={b.shape}, H.shape={h.shape}, Z.shape={z.shape}"
        )

    return h.astype(np.uint8)


def cycle_basis(boundaries: BoundaryMatrices, k: int) -> np.ndarray:
    """
    Basis for Z_k = ker(d_k).

    For k = 0, all 0-chains are cycles.
    """
    c_k = boundaries.num_simplices(k)

    if k == 0:
        return np.eye(c_k, dtype=np.uint8)

    d_k = boundaries.matrix(k)
    return _as_f2(f2.kernel_basis(d_k))


def boundary_basis(boundaries: BoundaryMatrices, k: int) -> np.ndarray:
    """
    Basis for B_k = im(d_{k+1}).
    """
    c_k = boundaries.num_simplices(k)

    if k + 1 not in boundaries.boundary:
        return _zero_matrix(c_k, 0)

    d_next = boundaries.matrix(k + 1)
    return _as_f2(f2.image_basis(d_next))


def compute_homology_basis(boundaries: BoundaryMatrices, k: int) -> HomologyBasis:
    """
    Compute explicit representatives for H_k over F_2.
    """
    c_k = boundaries.num_simplices(k)

    t0 = perf_counter()
    z = cycle_basis(boundaries, k)
    t_cycle = perf_counter() - t0

    t0 = perf_counter()
    b = boundary_basis(boundaries, k)
    t_boundary = perf_counter() - t0

    t0 = perf_counter()
    h = _quotient_representatives(z, b)
    t_quotient = perf_counter() - t0

    expected_betti = z.shape[1] - b.shape[1]

    if h.shape[1] != expected_betti:
        raise ValueError(
            f"Homology basis dimension mismatch in dimension {k}: "
            f"got {h.shape[1]} reps, expected {expected_betti}."
        )

    timings_dict = {
            "cycle_basis": t_cycle,
            "boundary_basis": t_boundary,
            "quotient_reps": t_quotient,
            "total": t_cycle + t_boundary + t_quotient
        }

    #print(timings_dict)

    return HomologyBasis(
        dim=k,
        chain_dim=c_k,
        cycle_basis=z,
        boundary_basis=b,
        homology_reps=h,
        timings=timings_dict
    )
