r"""
Real work starts. Initial approach is:
  - take each source homology representation
  - push through the chain map (should be fast for CSR)
  - map to target

Inclusion map looks like $F_k: C_k(source) \rightarrow C_k(target)$.

so the homology needs to respect $H_k(source) \rightarrow H_k(target)$
and I need to reference back to the proffs in the paper to stabilize
this claim.

Why this makes sense to me: decomposition seems to be the
major goal. This is aligned with work in aligning LLM-KG spaces
via optimal transport via shortcuts, and further engages the idea
of using landmarks (plus mutual information?) to make this
even more efficient. Seed of an idea here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.algebra import f2
from src.complexes.homology_basis import HomologyBasis
from src.maps.inclusion import InclusionMap


@dataclass
class HomologyMap:
    """
    container for the homology map
    """
    source: HomologyBasis
    target: HomologyBasis
    matrix: np.ndarray

    @property
    def dim(self) -> int:
        """

        :return: source dimension
        """
        return self.source.dim

    @property
    def shape(self) -> tuple[int, int]:
        """

        :return: shape of homology maps
        """
        return self.matrix.shape


def induced_homology_map(inclusion: InclusionMap,
                         source_basis: HomologyBasis,
                         target_basis: HomologyBasis) -> HomologyMap:
    r"""
    Compute induced map $H_k(source) \rightarrow H_k(target)$
    where the output matrix has shape target_basis.betti x source_basis.betti

    :param inclusion: including map object.
    :param source_basis: source basis object.
    :param target_basis: target basis object.
    :return: HomologyMap object.
    """
    if source_basis.dim != target_basis.dim:
        raise ValueError(f"Dim mismatch: source {source_basis.dim} and target {target_basis.dim}")
    k = source_basis.dim
    chain_map = inclusion.matrix(k)
    if source_basis.betti == 0:
        return HomologyMap(source=source_basis, target=target_basis,
                           matrix=np.zeros((target_basis.betti, 0), dtype=np.uint8))
    if target_basis.betti == 0:
        return HomologyMap(source=source_basis, target=target_basis,
                           matrix=np.zeros((0, source_basis.betti), dtype=np.uint8))

    source_reps = f2.as_uint8_mod2(source_basis.homology_reps)
    target_reps = f2.as_uint8_mod2(target_basis.homology_reps)
    # Keep the chain map sparse.  Inclusion matrices have one nonzero per
    # surviving source simplex, so densifying them before multiplication can
    # dominate module-map construction.
    pushed_reps = f2.as_uint8_mod2(chain_map @ source_reps)
    target_decomp = np.hstack(
        [
            f2.as_uint8_mod2(target_basis.boundary_basis),
            f2.as_uint8_mod2(target_basis.homology_reps)
        ]
    )

    try:
        coords = f2.solve_coordinates(
            basis=target_decomp,
            vectors=pushed_reps,
        )
    except ValueError as exc:
        target_cycle_basis = f2.as_uint8_mod2(target_basis.cycle_basis)

        rank_target_decomp = f2.rank(target_decomp)
        rank_target_cycles = f2.rank(target_cycle_basis)
        rank_with_pushed = f2.rank(np.hstack([target_decomp, pushed_reps]))

        raise ValueError(
            "Failed to express pushed homology representatives in "
            "span(target boundaries + target homology reps).\n"
            f"dim={k}\n"
            f"source_betti={source_basis.betti}\n"
            f"target_betti={target_basis.betti}\n"
            f"chain_map.shape={chain_map.shape}\n"
            f"source_reps.shape={source_reps.shape}\n"
            f"pushed_reps.shape={pushed_reps.shape}\n"
            f"target_boundaries.shape={target_basis.boundary_basis.shape}\n"
            f"target_reps.shape={target_reps.shape}\n"
            f"target_decomposition.shape={target_decomp.shape}\n"
            f"target_cycle_basis.shape={target_cycle_basis.shape}\n"
            f"rank(target_decomposition)={rank_target_decomp}\n"
            f"rank(target_cycle_basis)={rank_target_cycles}\n"
            f"rank([target_decomposition | pushed_reps])={rank_with_pushed}\n"
        ) from exc

    coords = f2.as_uint8_mod2(coords)

    if coords.ndim != 2:
        raise ValueError(f"Expected coordinate matrix to be 2D, got shape {coords.shape}.")

    boundary_dim = target_basis.boundary_basis.shape[1]
    matrix = coords[boundary_dim:, :] % 2

    expected_shape = (target_basis.betti, source_basis.betti)

    if matrix.shape != expected_shape:
        raise ValueError(
            f"Matrix shape mismatch: expected {expected_shape}, got {matrix.shape}. "
            f"coords.shape={coords.shape}, "
            f"target_decomposition.shape={target_decomp.shape}, "
            f"pushed_reps.shape={pushed_reps.shape}"
        )
    return HomologyMap(source=source_basis,
                       target=target_basis,
                       matrix=matrix.astype(np.uint8))
