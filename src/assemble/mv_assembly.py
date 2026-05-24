r"""
First pass at the Mayer-Vietoris layer.

First idea:
  - fixed-scale 1D assembly
    $\beta_k(M) = dim coker(f_k) + dim ker(f_{k-1})$ where
    $f_k: \bigoplus_i H_k (M_i \cap M_{i+1}) \rightarrow \bigoplus_i H_k(M_i)$
    matches Algorithm 3.8

Practically, assemble global Betti numbers from the local homologies for 1-D covers
  - pieces: $M_0, M_1, \ldots, M_r$
  - overlaps: $M_0 \cap M_1 \cap \ldots \cap M_r$
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from src.algebra import f2
from src.parallel.local import LocalResult
from src.maps.inclusion import build_inclusion_map
from src.maps.homology_map import induced_homology_map


@dataclass
class MVBlockMap:
    """
    Block map for f_k, which has shape
    dir.sum over pieces H_k(piece) x dir.sum over overlaps H_k(overlap)
    """
    dim: int
    matrix: np.ndarray
    piece_offsets: Dict[str, Tuple[int, int]]
    overlap_offsets: Dict[str, Tuple[int, int]]

    @property
    def domain_dim(self) -> int:
        """

        :return: dim of the domain
        """
        return self.matrix.shape[1]

    @property
    def target_dim(self) -> int:
        """

        :return: dim of the target
        """
        return self.matrix.shape[0]

    @property
    def rank(self) -> int:
        """

        :return: rank of input matrix
        """
        return f2.rank(self.matrix)

    @property
    def nullity(self) -> int:
        """

        :return: null space dim
        """
        return self.domain_dim - self.rank

    @property
    def coker_dim(self) -> int:
        """

        :return: cokernel dimension
        """
        return self.target_dim - self.rank


@dataclass
class MVAssemblyResult:
    """
    container for the results of the assembly.
    """
    betti: Dict[int, int]
    block_maps: Dict[int, MVBlockMap]

    def beta(self, k:int) -> int:
        """

        :param k: index
        :return: kth Betti number
        """
        return self.betti.get(k, 0)

    def summary(self) -> str:
        """

        :return: summary string for logging
        """
        parts = [f"beta_{k}={self.betti[k]}" for k in sorted(self.betti)]
        return "MVAssemblyResult(" + ", ".join(parts) + ")"


def _offsets(ids: List[str], dims: Dict[int, str]) -> Dict[str, Tuple[int, int]]:
    """
    Build blocks for [start, stop) for a list of ids.

    :param ids: list of string ids
    :param dims: dictionary of indexed offsets
    :return: dictionary map of offsets
    """
    out: Dict[str, Tuple[int, int]] = {}
    cur = 0
    for _id in ids:
        dim = dims[_id]
        out[_id] = (cur, cur + dim)
        cur += dim
    return out


def build_mv_block_map(dim: int,
                       pieces: List[LocalResult],
                       overlaps: List[LocalResult]) -> MVBlockMap:
    """

    :param dim: dimension of consideration
    :param pieces: list of all pieces
    :param overlaps: list of all overlaps
    :return: block map object
    """
    piece_ids = [p.task.task_id for p in pieces]
    overlap_ids = [o.task.task_id for o in overlaps]

    piece_dims = {
        p.task.task_id: p.bases[dim].betti
        for p in pieces
    }
    overlap_dims = {
        o.task.task_id: o.bases[dim].betti
        for o in overlaps
    }

    piece_offsets = _offsets(piece_ids, piece_dims)
    overlap_offsets = _offsets(overlap_ids, overlap_dims)

    target_dim = sum(piece_dims.values())
    domain_dim = sum(overlap_dims.values())

    matrix = np.zeros((target_dim, domain_dim), dtype=np.uint8)

    for i, overlap in enumerate(overlaps):
        left_piece = pieces[i]
        right_piece = pieces[i + 1]

        overlap_id = overlap.task.task_id
        o_start, o_stop = overlap_offsets[overlap_id]

        # Nothing to map from if H_dim(overlap) is zero.
        if o_start == o_stop:
            continue

        # left inclusion: overlap -> left piece
        left_inclusion = build_inclusion_map(
            source=overlap.rips,
            target=left_piece.rips,
        )
        left_hmap = induced_homology_map(
            left_inclusion,
            source_basis=overlap.bases[dim],
            target_basis=left_piece.bases[dim],
        )

        left_id = left_piece.task.task_id
        l_start, l_stop = piece_offsets[left_id]

        matrix[l_start:l_stop, o_start:o_stop] ^= left_hmap.matrix

        # right inclusion: overlap -> right piece
        right_inclusion = build_inclusion_map(
            source=overlap.rips,
            target=right_piece.rips,
        )
        right_hmap = induced_homology_map(
            right_inclusion,
            source_basis=overlap.bases[dim],
            target_basis=right_piece.bases[dim],
        )

        right_id = right_piece.task.task_id
        r_start, r_stop = piece_offsets[right_id]

        # Over F_2, subtraction equals addition.
        matrix[r_start:r_stop, o_start:o_stop] ^= right_hmap.matrix

    return MVBlockMap(
        dim=dim,
        matrix=matrix,
        piece_offsets=piece_offsets,
        overlap_offsets=overlap_offsets,
    )


def assemble_betti_from_block_maps(
    block_maps: Dict[int, MVBlockMap],
    max_homology_dim: int,
) -> Dict[int, int]:
    """
    Compute beta_k = dim coker(f_k) + dim ker(f_{k-1}).
    For k = 0, ker(f_{-1}) is defined to be 0.

    :param: dictionary of block map objects
    :param max_homology_dim: maximum homology dimension
    :return: Betti numbers per homology dimension
    """
    betti: Dict[int, int] = {}

    for k in range(max_homology_dim + 1):
        if k not in block_maps:
            raise ValueError(f"Missing block map f_{k}.")

        coker_dim = block_maps[k].coker_dim

        if k == 0:
            kernel_prev_dim = 0
        else:
            kernel_prev_dim = block_maps[k - 1].nullity

        betti[k] = coker_dim + kernel_prev_dim

    return betti


def assemble_1d_mayer_vietoris(
    pieces: List[LocalResult],
    overlaps: List[LocalResult],
    max_homology_dim: int,
) -> MVAssemblyResult:
    """
    Assemble global fixed-scale Betti numbers from a 1D cover.
    This builds f_k for k = 0, ..., max_homology_dim and then applies:
        beta_k = dim coker(f_k) + dim ker(f_{k-1})
    :param pieces: list of local results
    :param overlaps: list of local results
    :param max_homology_dim: maximum homology dimension
    :return: MVAssemblyResult object
    """
    if len(pieces) == 0:
        raise ValueError("Need at least one piece.")

    if len(pieces) == 1:
        # Degenerate cover: global object is just the single piece.
        betti = {
            k: pieces[0].homology.beta(k)
            for k in range(max_homology_dim + 1)
        }

        block_maps = {
            k: MVBlockMap(
                dim=k,
                matrix=np.zeros((pieces[0].bases[k].betti, 0), dtype=np.uint8),
                piece_offsets={pieces[0].task.task_id: (0, pieces[0].bases[k].betti)},
                overlap_offsets={},
            )
            for k in range(max_homology_dim + 1)
        }

        return MVAssemblyResult(
            betti=betti,
            block_maps=block_maps,
        )

    block_maps = {
        k: build_mv_block_map(
            dim=k,
            pieces=pieces,
            overlaps=overlaps,
        )
        for k in range(max_homology_dim + 1)
    }

    betti = assemble_betti_from_block_maps(
        block_maps=block_maps,
        max_homology_dim=max_homology_dim,
    )

    return MVAssemblyResult(
        betti=betti,
        block_maps=block_maps,
    )
