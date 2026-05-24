"""
Compute Betti numbers from the boundary matrices.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from src.algebra import f2
from src.complexes.boundary import BoundaryMatrices
from src.complexes.rips import RipsComplex


@dataclass
class HomologyResult:
    """
    Container for the outputs of homology computation
    """
    betti: Dict[int, int]
    cycle_dim: Dict[int, int]
    boundary_dim: Dict[int, int]
    chain_dim: Dict[int, int]

    def beta(self, k: int) -> int:
        """

        :param k: kth index
        :return: kth Betti number
        """
        return self.betti.get(k, 0)

    def summary(self) -> str:
        """
        Logging for homology computation
        :return: string
        """
        parts = [
            f"beta_{k}={self.betti[k]}"
            for k in sorted(self.betti)
        ]
        return "HomologyResult(" + ", ".join(parts) + ")"


def chain_dimension(boundaries: BoundaryMatrices, k: int) -> int:
    """
    Return dim C_k, the number of k-simplices.

    :param boundaries: Boundary matrices.
    :param k: dimension we are inspecting.
    """
    return boundaries.num_simplices(k)


def cycle_dimension(boundaries: BoundaryMatrices, k: int) -> int:
    """
    Return dim ker(d_k). For k = 0, d_0 is the zero map C_0 -> 0, so every 0-chain is a cycle.

    :param boundaries: Boundary matrices.
    :param k: dimension we are inspecting.
    :return dim: cycle dimension.
    """
    c_k = chain_dimension(boundaries, k)

    if k == 0:
        return c_k

    d_k = boundaries.matrix(k)
    return f2.nullity(d_k)


def boundary_dimension(boundaries: BoundaryMatrices, k: int) -> int:
    """
    Return dim im(d_{k+1}), the dimension of k-boundaries.

    If d_{k+1} is unavailable, then there are no known (k+1)-chains in this
    finite truncated complex, so this is 0.
    """
    if k + 1 not in boundaries.boundary:
        return 0

    d_next = boundaries.matrix(k + 1)
    return f2.rank(d_next)


def compute_homology(
    rips: RipsComplex,
    boundaries: BoundaryMatrices,
    max_dim: int | None = None,
) -> HomologyResult:
    """
    Compute fixed-scale Betti numbers up to max_dim.
    To correctly compute beta_k, the complex must include boundaries
        d_{k+1}. Therefore, to compute beta up to dimension max_dim, the Rips
        complex should usually be built with max_dim + 1.
    To compute beta_1, build the Rips complex with max_dim=2.
    """
    if max_dim is None:
        max_dim = rips.max_dim

    betti: Dict[int, int] = {}
    cycle_dim: Dict[int, int] = {}
    boundary_dim: Dict[int, int] = {}
    chain_dim: Dict[int, int] = {}

    for k in range(max_dim + 1):
        chain_dim[k] = chain_dimension(boundaries, k)
        cycle_dim[k] = cycle_dimension(boundaries, k)
        boundary_dim[k] = boundary_dimension(boundaries, k)
        betti[k] = cycle_dim[k] - boundary_dim[k]

        if betti[k] < 0:
            raise ValueError(
                f"Computed negative beta_{k}={betti[k]}. "
                f"cycle_dim={cycle_dim[k]}, boundary_dim={boundary_dim[k]}."
            )

    return HomologyResult(
        betti=betti,
        cycle_dim=cycle_dim,
        boundary_dim=boundary_dim,
        chain_dim=chain_dim,
    )
