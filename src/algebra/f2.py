"""
Implements rank, ker and im dimensions over $mathbb{F}_2$.

Could be improved for speed later on, just a first draft.
Actually, it would be a waste to implement things like rref in
base Python. After some research, it looks like the galois
library has some of what I need here.
After experiments, it was too slow and replaced.

Future options:
1. bit-packed custom GF(2) elimination with NumPy uint64
2. numba-compiled GF(2) elimination
3. M4RI bindings / Sage-style backend
4. Rust-backed GF(2) package
5. C++ implementation
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import issparse


def as_uint8_mod2(a) -> np.ndarray:
    """
    Mod 2 int helper.
    :param a: value
    :return: array
    """
    if issparse(a):
        a = a.toarray()
    return np.asarray(a, dtype=np.uint8) % 2


def rank(a) -> int:
    """
    Matrix rank over $mathbb{F}_2$$

    :param a: array-like object
    :return: int, rank.
    """
    _, pivots = rref_with_pivots(a)
    return len(pivots)


def nullity(a) -> int:
    """
    Dimension of the kernel over F_2.

    :param a: array-like object
    :return: int, value of null dim.
    """
    a = as_uint8_mod2(a)
    return a.shape[1] - rank(a)


def kernel_basis(a) -> np.ndarray:
    """
    Return columns forming a basis for ker(a) over F_2.
    If a has shape (m, n), output has shape (n, nullity).

    :param a: array-like object
    :return: array, columns forming a basis for ker(a) over F_2
    """
    a = as_uint8_mod2(a)

    if a.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {a.shape}.")

    _, n = a.shape
    rref, pivots = rref_with_pivots(a)

    pivot_set = set(pivots)
    free_cols = [j for j in range(n) if j not in pivot_set]

    if not free_cols:
        return np.zeros((n, 0), dtype=np.uint8)

    k = np.zeros((n, len(free_cols)), dtype=np.uint8)

    for basis_col, free_col in enumerate(free_cols):
        x = np.zeros(n, dtype=np.uint8)
        x[free_col] = 1

        for row, pivot_col in enumerate(pivots):
            x[pivot_col] = rref[row, free_col]

        k[:, basis_col] = x

    return k


def row_reduce(a) -> np.ndarray:
    """
    RREF over F_2.

    :param a: array-like object
    :return: array
    """
    r, _ = rref_with_pivots(a)
    return r


def image_basis(a) -> np.ndarray:
    """
    Return independent original columns spanning im(a).
    Shape: rows(a) x rank(a).

    :param a: array-like object
    :return: array, columns spanning image
    """
    a = as_uint8_mod2(a)

    if a.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {a.shape}.")

    if a.shape[1] == 0:
        return np.zeros((a.shape[0], 0), dtype=np.uint8)

    _, pivots = rref_with_pivots(a)

    if not pivots:
        return np.zeros((a.shape[0], 0), dtype=np.uint8)

    return a[:, pivots].copy()


def pivot_columns_from_rref(rref_matrix) -> list[int]:
    """
    Infer pivot columns from a row-reduced matrix over F_2.

    :param rref_matrix: numpy matrix in rref form
    :return: list of pivot column indices
    """
    r = as_uint8_mod2(rref_matrix)

    pivots = []
    for i in range(r.shape[0]):
        nz = np.flatnonzero(r[i])
        if len(nz) > 0:
            pivots.append(int(nz[0]))

    return pivots


def rref_with_pivots(a) -> tuple[np.ndarray, list[int]]:
    """
    Reduced row echelon form over F_2.

    :param a: array-like object
    :rtrurn: tuple of a and pivot_cols
    """
    a = as_uint8_mod2(a).copy()

    if a.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {a.shape}.")

    m, n = a.shape
    pivot_cols = []

    row = 0

    for col in range(n):
        pivot_offsets = np.flatnonzero(a[row:, col])
        if len(pivot_offsets) == 0:
            continue
        pivot = row + int(pivot_offsets[0])
        if pivot != row:
            a[[row, pivot], :] = a[[pivot, row], :]

        elim_rows = np.flatnonzero(a[:, col])
        elim_rows = elim_rows[elim_rows != row]
        if len(elim_rows) > 0:
            a[elim_rows, :] ^= a[row, :]

        pivot_cols.append(col)
        row += 1

        if row == m:
            break

    return a, pivot_cols


def solve_coordinates(basis, vectors) -> np.ndarray:
    """
    Solve basis @ coords = vectors over F_2.

    :param basis: matrix of shape (m, r)
    :param vectors: matrix of shape (m, s), or vector of shape (m,)

    :return coords: matrix of shape (r, s)
    """
    b = as_uint8_mod2(basis)
    v = as_uint8_mod2(vectors)

    if b.ndim != 2:
        raise ValueError(f"basis must be 2D, got shape {b.shape}.")

    if v.ndim == 1:
        v = v.reshape(-1, 1)

    if v.ndim != 2:
        raise ValueError(f"vectors must be 2D after normalization, got shape {v.shape}.")

    if b.shape[0] != v.shape[0]:
        raise ValueError(
            f"basis has {b.shape[0]} rows but vectors have {v.shape[0]} rows."
        )

    _, r = b.shape
    _, s = v.shape

    if r == 0:
        if np.any(v):
            raise ValueError("Cannot express nonzero vectors in a zero-dimensional span.")
        return np.zeros((0, s), dtype=np.uint8)

    # Solve all right-hand sides in one elimination pass
    augmented = np.hstack([b, v])
    rref, pivots = rref_with_pivots(augmented)

    rhs_pivots = [p for p in pivots if p >= r]
    if rhs_pivots:
        raise ValueError("At least one vector is not in the span of the provided basis.")

    coords = np.zeros((r, s), dtype=np.uint8)

    for row, pivot_col in enumerate(pivots):
        if pivot_col < r:
            coords[pivot_col, :] = rref[row, r:r + s]

    return coords % 2
