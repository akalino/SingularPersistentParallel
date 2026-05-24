r"""
Chain-level inclusion maps between local Vietoris-Rips complexes.
If A is overlap and B is cover, then every simplex of A should also
appear in B if both complexes were built at the same epsilon and max_dim.

So build the sparse chain map
$C_k(A) \rightarrow C_k(B)$
for each k.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from src.complexes.rips import RipsComplex


@dataclass
class InclusionMap:
    """
    container for inclusion map
    """
    source: RipsComplex
    target: RipsComplex
    chain_maps: Dict[int, csr_matrix]

    def matrix(self, k: int) -> csr_matrix:
        """
        Return the chain map C_k(source) -> C_k(target).

        :param k: int of step in the chain
        """
        return self.chain_maps[k]


def simplex_lookup(rips: RipsComplex, dim: int) -> dict[tuple[int, ...], int]:
    """
    Helper to map simplex vertex tuple to its index in rips.simplices[dim].
    Could be moved to utils if this is a repeat fn used in other scripts.

    :param rips: RipsComplex
    :param dim: int
    :return: dict[tuple[int, ...], int]
    """
    return {
        simplex.vertices: i
        for i, simplex in enumerate(rips.simplices.get(dim, []))
    }


def build_inclusion_map(
    source: RipsComplex,
    target: RipsComplex,
    *,
    strict: bool = True,
) -> InclusionMap:
    """
    Build chain maps C_k(source) -> C_k(target) for all dimensions.

    :param source: smaller complex, usually an overlap
    :param target: larger complex, usually one of the neighboring cover pieces
    :param strict:
        If True, raise an error when a source simplex is missing in target.
        If False, silently drops missing simplices-- for the VR strict=True is the right default

    :return: InclusionMap with one sparse matrix per dimension.
    """
    max_dim = min(source.max_dim, target.max_dim)
    chain_maps: Dict[int, csr_matrix] = {}

    for k in range(max_dim + 1):
        source_simplices = source.simplices.get(k, [])
        target_simplices = target.simplices.get(k, [])
        target_lookup = simplex_lookup(target, k)

        rows = []
        cols = []

        for col, simplex in enumerate(source_simplices):
            row = target_lookup.get(simplex.vertices)

            if row is None:
                if strict:
                    raise ValueError(
                        f"Source simplex {simplex.vertices} in dimension {k} "
                        f"does not appear in target complex."
                    )
                continue

            rows.append(row)
            cols.append(col)

        data = np.ones(len(rows), dtype=np.uint8)

        mat = coo_matrix(
            (data, (rows, cols)),
            shape=(len(target_simplices), len(source_simplices)),
            dtype=np.uint8,
        ).tocsr()

        chain_maps[k] = mat

    return InclusionMap(
        source=source,
        target=target,
        chain_maps=chain_maps,
    )


def check_chain_map(
    inclusion: InclusionMap,
) -> bool:
    """
    Check chain-map compatibility:

        d_target,k F_k = F_{k-1} d_source,k

    for all k >= 1.

    This requires boundary matrices to have already been attached externally,
    so for now this is left as a placeholder.

    We will implement the real version once boundary matrices are part of a
    combined complex object or passed in directly.
    """
    raise NotImplementedError(
        "Use check_inclusion_commutes from a later test/helper once boundaries "
        "are passed explicitly."
    )
