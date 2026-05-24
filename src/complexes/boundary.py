r"""
Containers for boundary matrix tracking.
This does not compute homology, rather sets up the
chain complex matrices
$\partial_k: C_k \rightarrow C_{k-1}$.

This builds:
  - simplex index map (simplex tuple -> column index)
  - boundary matrices over $\mathbb{F}_2$ (rows k-1 simplices, columns k-simplices)
  - convert to sparse matrices in (CSR)
  - verify that they form a chain $\partial_{k-1} \partial_k = 0$
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.sparse import csr_matrix, coo_matrix

from src.complexes.rips import RipsComplex


SimplexKey = Tuple[int, ...]

@dataclass
class BoundaryMatrices:
    """
    container for the boundary matrices
    """
    simplex_index: dict[int, dict[tuple[int, ...], int]]
    boundary: dict[int, csr_matrix]

    def matrix(self, k: int) -> csr_matrix:
        r"""
        Builds the matrix for $\partial_k: C_k \rightarrow C_{k-1}$.

        :param k: Index of step in the chain.
        :return: boundary matrix.
        """
        return self.boundary[k]

    def has_dim(self, k: int) -> bool:
        """

        :param k: index int
        :return: bool if k is in the dim
        """
        return k in self.simplex_index

    def num_simplices(self, k: int) -> int:
        """

        :param k: index int
        :return: length of the simplex at k
        """
        return len(self.simplex_index.get(k, {}))


def build_simplex_index(rips: RipsComplex) -> Dict[int, Dict[SimplexKey, int]]:
    """
    Builds the map from simplex vertex tuples to matrix indices.

    :param rips: RipsComplex object.
    :return: dict of simplex indices to be consumed by the boundary matrix.
    """
    simplex_index: Dict[int, Dict[SimplexKey, int]] = {}
    for dim, simplices in rips.simplices.items():
        simplex_index[dim] = {
            simplex.vertices: i for i, simplex in enumerate(simplices)
        }
    return simplex_index


def faces(simplex: SimplexKey) -> list[SimplexKey]:
    """
    Return codimension-one faces of a simplex.

    :param simplex: input simplex.
    :return: list of face tuples.
    """
    if len(simplex) <= 1:
        return []
    return [simplex[:i] +simplex[i+1:] for i in range(len(simplex))]


def build_boundary_matrices(rips: RipsComplex) -> BoundaryMatrices:
    r"""
    Builds the boundary matrices up to max_dim.
    All over $\mathbb{F}_2$, so 0 or 1 entries can be stored as CSR matrix.

    :param rips: RipsComplex object.
    :return: Stored matrices in BoundaryMatrix class.
    """
    simplex_index = build_simplex_index(rips)
    boundary: Dict[int, csr_matrix] = {}

    max_dim = rips.max_dim

    for k in range(1, max_dim + 1):
        k_simplices = rips.simplices.get(k, [])
        lower_idx = simplex_index.get(k - 1, {})
        rows = []
        cols = []
        for col, simplex in enumerate(k_simplices):
            for face in faces(simplex.vertices):
                if face not in lower_idx:
                    raise ValueError(f"Didn't find face {face}")
                rows.append(lower_idx[face])
                cols.append(col)
        data = np.ones(len(rows), dtype=np.uint8)
        mat = coo_matrix((data, (rows, cols)),
                         shape=(len(lower_idx), len(k_simplices)),
                         dtype=np.uint8).tocsr()
        boundary[k] = mat

    return BoundaryMatrices(simplex_index=simplex_index, boundary=boundary)


def check_chain_complex(boundaries: BoundaryMatrices) -> bool:
    """
    Checks that the chain multiplication resolves to zero.

    :param boundaries: dataclass housing all the boundary matrices.
    :return: boolean, if the chain checks out.
    """
    for k in sorted(boundaries.boundary):
        if k - 1 not in boundaries.boundary:
            continue
        d_k = boundaries.boundary[k]
        d_k1 = boundaries.boundary[k - 1]
        prod = d_k1 @ d_k

        # if prod.nnz == 0:
        #     print(f"Dims {k} and {k-1} resolved to 0")
        mod_dat = prod.data % 2
        if np.any(mod_dat != 0):
            return False
    return True
