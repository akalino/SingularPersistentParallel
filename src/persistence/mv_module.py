"""
Mayer-Vietoris block maps at the persistence-module level.

Given local persistence computations on:

    pieces:
        U_0, U_1, ..., U_r

    overlaps:
        U_0 ∩ U_1, U_1 ∩ U_2, ..., U_{r-1} ∩ U_r

this module builds, for each homology dimension k, the persistence-module map

    F_k : ⊕ H_k(overlaps) -> ⊕ H_k(pieces)

At each epsilon scale, this is the same block map used in fixed-scale
Mayer-Vietoris assembly. Across epsilon scales, these block maps should commute
with the persistence structure maps, so F_k is a PersistenceModuleMap.

This module does not yet compute kernel/cokernel persistence modules. It does
provide kernel/cokernel dimension curves, which recover the fixed-scale MV
Betti formula scale-by-scale:

    beta_k = dim coker(F_k) + dim ker(F_{k-1})
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np

from src.persistence.local import PersistenceComputationResult
from src.persistence.module import (
    PersistenceModule,
    PersistenceModuleMap,
    direct_sum_modules,
)
from src.persistence.quotient import (
    cokernel_module,
    kernel_module,
    relabel_module_dim,
)
from src.persistence.inclusion_module import build_inclusion_module_map_for_dim
from src.persistence.module import zero_module


@dataclass
class MVModuleBlockMap:
    """
    One Mayer-Vietoris persistence-module block map F_k.
    """

    dim: int
    pieces: list[PersistenceComputationResult]
    overlaps: list[PersistenceComputationResult]

    source_module: PersistenceModule
    target_module: PersistenceModule
    module_map: PersistenceModuleMap

    piece_offsets_by_scale: list[Dict[int, tuple[int, int]]]
    overlap_offsets_by_scale: list[Dict[int, tuple[int, int]]]

    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def epsilons(self) -> np.ndarray:
        """
        :return: one-dimensional array of epsilon values shared by source and target
        """
        return self.source_module.epsilons

    def map_at(self, scale_index: int) -> np.ndarray:
        """

        :param scale_index: index of epsilon scale
        :return: Matrix representing F_dim at the requested scale
        """
        return self.module_map.map_at(scale_index)

    def rank_at(self, scale_index: int) -> int:
        """

        :param scale_index: Index of the epsilon scale.
        :return: Rank of the map matrix at that scale.
        """
        return self.module_map.rank_at(scale_index)

    def kernel_dim_at(self, scale_index: int) -> int:
        """
        Return the kernel dimension at a single epsilon scale.

        :param scale_index: Index of the epsilon scale.
        :return: Dimension of ker(F_dim) at that scale.
        """
        return self.module_map.kernel_dim_at(scale_index)

    def cokernel_dim_at(self, scale_index: int) -> int:
        """
        Return the cokernel dimension at a single epsilon scale.

        :param scale_index: Index of the epsilon scale.
        :return: Dimension of coker(F_dim) at that scale.
        """
        return self.module_map.cokernel_dim_at(scale_index)

    def kernel_dim_curve(self) -> np.ndarray:
        """
        Return kernel dimensions over all epsilon scales.

        :return: Array whose i-th entry is ``dim ker(F_dim)`` at ``epsilons[i]``.
        """
        return self.module_map.kernel_dim_curve()

    def cokernel_dim_curve(self) -> np.ndarray:
        """
        Return cokernel dimensions over all epsilon scales.

        :return: Array whose i-th entry is ``dim coker(F_dim)`` at ``epsilons[i]``.
        """
        return self.module_map.cokernel_dim_curve()

    def kernel_module(self) -> PersistenceModule:
        """Return ker(F_dim) as a persistence module."""
        return kernel_module(
            self.module_map,
            metadata={
                "source": "mv_block_map",
                "operation": "kernel",
                "block_dim": int(self.dim),
            },
        )

    def cokernel_module(self) -> PersistenceModule:
        """Return coker(F_dim) as a persistence module."""
        return cokernel_module(
            self.module_map,
            metadata={
                "source": "mv_block_map",
                "operation": "cokernel",
                "block_dim": int(self.dim),
            },
        )

    def check_naturality(self) -> bool:
        """
        Check whether the block map commutes with persistence structure maps.

        :return: True if the map is natural across all adjacent epsilon scales.
        """
        return self.module_map.check_naturality()

    def summary(self) -> str:
        """

        :return: summary string with dimensions, kernel curve, and cokernel curve
        """
        return (
            "MVModuleBlockMap("
            f"dim={self.dim}, "
            f"num_scales={self.source_module.num_scales}, "
            f"source_dims={self.source_module.vector_dims.tolist()}, "
            f"target_dims={self.target_module.vector_dims.tolist()}, "
            f"kernel_dims={self.kernel_dim_curve().tolist()}, "
            f"cokernel_dims={self.cokernel_dim_curve().tolist()}"
            ")"
        )


@dataclass
class MVModuleAssemblyResult:
    """
    Mayer-Vietoris module-level block maps for dimensions 0..max_homology_dim.

    block_maps[k] is F_k.

    This result can already recover fixed-scale MV Betti curves via:

        beta_k(eps_i) = dim coker(F_k at eps_i)
                      + dim ker(F_{k-1} at eps_i)

    with ker(F_{-1}) = 0.
    """

    pieces: list[PersistenceComputationResult]
    overlaps: list[PersistenceComputationResult]
    max_homology_dim: int
    block_maps: Dict[int, MVModuleBlockMap]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def epsilons(self) -> np.ndarray:
        """
        Return the epsilon grid used by the assembly.

        :return: One-dimensional array of epsilon values.
        :raises ValueError: If no pieces or block maps are available.
        """
        if self.block_maps:
            return self.block_maps[min(self.block_maps)].epsilons

        if self.pieces:
            return self.pieces[0].epsilons

        raise ValueError("No pieces or block maps available.")

    def block_map(self, k: int) -> MVModuleBlockMap:
        """
        Return the Mayer--Vietoris block map in dimension k.

        :param k: Homological dimension.
        :return: Block map F_k
        """
        return self.block_maps[k]

    def beta_curve(self, k: int) -> np.ndarray:
        """
        Recover the Mayer-Vietoris Betti curve scale-by-scale.

        beta_k = dim coker(F_k) + dim ker(F_{k-1})
        """
        if k < 0 or k > self.max_homology_dim:
            raise ValueError(f"k={k} outside range 0..{self.max_homology_dim}.")

        coker = self.block_maps[k].cokernel_dim_curve()

        if k == 0:
            kernel_prev = np.zeros_like(coker)
        else:
            kernel_prev = self.block_maps[k - 1].kernel_dim_curve()

        return coker + kernel_prev

    def betti_curves(self) -> Dict[int, np.ndarray]:
        """
        Return Mayer--Vietoris Betti curves for all assembled dimensions

        :return: Dictionary mapping dimension k to the beta_k curve
        """
        return {
            k: self.beta_curve(k)
            for k in range(self.max_homology_dim + 1)
        }

    def persistence_module(self, k: int) -> PersistenceModule:
        """
        Return the MV persistence module for H_k of the union.

        On a 1D path cover, the Mayer--Vietoris exact sequence gives the
        scale-wise dimension formula

            beta_k = dim coker(F_k) + dim ker(F_{k-1}).

        At the persistence-module level, we represent this contribution as the
        direct sum coker(F_k) ⊕ ker(F_{k-1}), with ker(F_{-1}) omitted.
        The kernel term from F_{k-1} is relabelled as homological dimension k.
        """
        if k < 0 or k > self.max_homology_dim:
            raise ValueError(f"k={k} outside range 0..{self.max_homology_dim}.")

        coker = self.block_maps[k].cokernel_module()

        if k == 0:
            return relabel_module_dim(
                coker,
                0,
                metadata={
                    "kind": "mv_persistence_module",
                    "mv_dim": 0,
                    "summands": ["coker_F_0"],
                },
            )

        kernel_prev = relabel_module_dim(
            self.block_maps[k - 1].kernel_module(),
            k,
            metadata={
                "source": "mv_kernel_previous_block",
                "previous_block_dim": k - 1,
            },
        )

        return direct_sum_modules(
            [coker, kernel_prev],
            metadata={
                "kind": "mv_persistence_module",
                "mv_dim": int(k),
                "summands": [f"coker_F_{k}", f"ker_F_{k - 1}"],
            },
        )

    def persistence_modules(self) -> Dict[int, PersistenceModule]:
        """
        Construct assembled Mayer--Vietoris persistence modules in all dimensions

        :return: dictionary mapping dimension k to the assembled MV module
        """
        return {
            k: self.persistence_module(k)
            for k in range(self.max_homology_dim + 1)
        }

    def barcode(self, k: int, **kwargs):
        """Return the barcode decomposition of the MV H_k module."""
        return self.persistence_module(k).barcode(**kwargs)

    def barcodes(self, **kwargs) -> Dict[int, Any]:
        """
        Return barcode decompositions for all assembled dimensions

        :param kwargs: Additional keyword arguments forwarded to each barcode call
        :return: dictionary mapping dimension k to its barcode decomposition
        """
        return {
            k: self.barcode(k, **kwargs)
            for k in range(self.max_homology_dim + 1)
        }

    def check_naturality(self) -> bool:
        """
        Check naturality for every Mayer--Vietoris block map in the assembly

        :return: true if all block maps commute with persistence structure maps
        """
        return all(
            block.check_naturality()
            for block in self.block_maps.values()
        )

    def summary(self) -> str:
        parts = [
            "MVModuleAssemblyResult(",
            f"num_pieces={len(self.pieces)}",
            f"num_overlaps={len(self.overlaps)}",
            f"num_scales={len(self.epsilons)}",
            f"max_homology_dim={self.max_homology_dim}",
        ]

        for k in range(self.max_homology_dim + 1):
            parts.append(f"beta_{k}={self.beta_curve(k).tolist()}")

        parts.append(")")
        return ", ".join(parts)


def _validate_piece_overlap_counts(
    pieces: list[PersistenceComputationResult],
    overlaps: list[PersistenceComputationResult],
) -> None:
    if len(pieces) == 0:
        raise ValueError("Need at least one piece.")

    expected_overlaps = max(0, len(pieces) - 1)

    if len(overlaps) != expected_overlaps:
        raise ValueError(
            f"Expected {expected_overlaps} overlaps for {len(pieces)} pieces, "
            f"got {len(overlaps)}."
        )


def _validate_same_schedule(
    items: list[PersistenceComputationResult],
) -> None:
    if len(items) == 0:
        return

    eps = np.asarray(items[0].epsilons, dtype=float)

    for i, item in enumerate(items[1:], start=1):
        if not np.array_equal(eps, np.asarray(item.epsilons, dtype=float)):
            raise ValueError(f"Persistence computation {i} has a different epsilon grid.")


def _validate_homology_dim(
    items: list[PersistenceComputationResult],
    max_homology_dim: int,
) -> None:
    for i, item in enumerate(items):
        if item.max_homology_dim < max_homology_dim:
            raise ValueError(
                f"Item {i} has max_homology_dim={item.max_homology_dim}, "
                f"but requested {max_homology_dim}."
            )


def _offsets_from_dims(dims: list[int]) -> Dict[int, tuple[int, int]]:
    """
    Build block offsets [start, stop) for a list of vector-space dimensions.
    """
    out: Dict[int, tuple[int, int]] = {}
    cursor = 0

    for i, dim in enumerate(dims):
        dim = int(dim)
        out[i] = (cursor, cursor + dim)
        cursor += dim

    return out


def _direct_sum_or_zero(
    modules: list[PersistenceModule],
    *,
    dim: int,
    epsilons: np.ndarray,
    metadata: Dict[str, Any] | None = None,
) -> PersistenceModule:
    """
    Direct sum helper.

    In normal MV block maps, pieces are nonempty. Overlaps can be empty only
    when there is one piece. In that case the source direct sum is the zero
    module.
    """
    if len(modules) > 0:
        return direct_sum_modules(
            modules,
            metadata={} if metadata is None else metadata,
        )

    return zero_module(
        dim=dim,
        epsilons=epsilons,
        metadata={} if metadata is None else metadata,
    )


def build_mv_module_block_map(
    *,
    dim: int,
    pieces: list[PersistenceComputationResult],
    overlaps: list[PersistenceComputationResult],
    check_naturality: bool = True,
    inclusion_cache: Dict[tuple[int, int, bool], Any] | None = None,
) -> MVModuleBlockMap:
    """
    Build the module-level Mayer-Vietoris block map F_dim.

    Assumes:
        overlaps[i] = pieces[i] ∩ pieces[i + 1]

    Source module:
        ⊕_i H_dim(overlaps[i])

    Target module:
        ⊕_i H_dim(pieces[i])

    At each scale, the overlap class maps into both neighboring pieces. Over F_2,
    the classical sign difference does not matter, so we add both inclusions.
    """
    _validate_piece_overlap_counts(pieces, overlaps)
    _validate_same_schedule(pieces + overlaps)
    _validate_homology_dim(pieces + overlaps, dim)

    epsilons = pieces[0].epsilons

    piece_modules = [
        piece.module(dim)
        for piece in pieces
    ]

    overlap_modules = [
        overlap.module(dim)
        for overlap in overlaps
    ]

    target_module = _direct_sum_or_zero(
        piece_modules,
        dim=dim,
        epsilons=epsilons,
        metadata={
            "kind": "mv_target_pieces",
            "dim": dim,
        },
    )

    source_module = _direct_sum_or_zero(
        overlap_modules,
        dim=dim,
        epsilons=epsilons,
        metadata={
            "kind": "mv_source_overlaps",
            "dim": dim,
        },
    )

    # Precompute overlap -> left/right piece module maps.
    left_maps = []
    right_maps = []

    for i, overlap in enumerate(overlaps):
        left_piece = pieces[i]
        right_piece = pieces[i + 1]

        left_maps.append(
            build_inclusion_module_map_for_dim(
                source=overlap,
                target=left_piece,
                dim=dim,
                strict=True,
                check_naturality=check_naturality,
                metadata={
                    "kind": "mv_left_inclusion",
                    "overlap_index": i,
                    "piece_index": i,
                    "dim": dim,
                },
                inclusion_cache=inclusion_cache,
            )
        )

        right_maps.append(
            build_inclusion_module_map_for_dim(
                source=overlap,
                target=right_piece,
                dim=dim,
                strict=True,
                check_naturality=check_naturality,
                metadata={
                    "kind": "mv_right_inclusion",
                    "overlap_index": i,
                    "piece_index": i + 1,
                    "dim": dim,
                },
                inclusion_cache=inclusion_cache,
            )
        )

    scale_matrices = []
    piece_offsets_by_scale = []
    overlap_offsets_by_scale = []

    for scale_index in range(len(epsilons)):
        piece_dims = [
            int(piece.module(dim).vector_dims[scale_index])
            for piece in pieces
        ]

        overlap_dims = [
            int(overlap.module(dim).vector_dims[scale_index])
            for overlap in overlaps
        ]

        piece_offsets = _offsets_from_dims(piece_dims)
        overlap_offsets = _offsets_from_dims(overlap_dims)

        target_dim = int(sum(piece_dims))
        source_dim = int(sum(overlap_dims))

        matrix = np.zeros((target_dim, source_dim), dtype=np.uint8)

        for i, overlap in enumerate(overlaps):
            o_start, o_stop = overlap_offsets[i]

            # Empty source block: nothing to place.
            if o_start == o_stop:
                continue

            # overlap_i -> piece_i
            l_start, l_stop = piece_offsets[i]
            left_matrix = left_maps[i].map_at(scale_index)

            expected_left_shape = (l_stop - l_start, o_stop - o_start)
            if left_matrix.shape != expected_left_shape:
                raise ValueError(
                    f"Left inclusion block shape mismatch at scale {scale_index}, "
                    f"overlap {i}: expected {expected_left_shape}, got {left_matrix.shape}."
                )

            matrix[l_start:l_stop, o_start:o_stop] ^= left_matrix

            # overlap_i -> piece_{i+1}
            r_start, r_stop = piece_offsets[i + 1]
            right_matrix = right_maps[i].map_at(scale_index)

            expected_right_shape = (r_stop - r_start, o_stop - o_start)
            if right_matrix.shape != expected_right_shape:
                raise ValueError(
                    f"Right inclusion block shape mismatch at scale {scale_index}, "
                    f"overlap {i}: expected {expected_right_shape}, got {right_matrix.shape}."
                )

            matrix[r_start:r_stop, o_start:o_stop] ^= right_matrix

        scale_matrices.append(matrix)
        piece_offsets_by_scale.append(piece_offsets)
        overlap_offsets_by_scale.append(overlap_offsets)

    module_map = PersistenceModuleMap(
        source=source_module,
        target=target_module,
        maps=scale_matrices,
        metadata={
            "kind": "mv_block_map",
            "dim": dim,
        },
    )

    if check_naturality and not module_map.check_naturality():
        raise ValueError(f"MV module block map F_{dim} failed naturality.")

    return MVModuleBlockMap(
        dim=dim,
        pieces=pieces,
        overlaps=overlaps,
        source_module=source_module,
        target_module=target_module,
        module_map=module_map,
        piece_offsets_by_scale=piece_offsets_by_scale,
        overlap_offsets_by_scale=overlap_offsets_by_scale,
        metadata={
            "kind": "mv_block_map",
            "dim": dim,
        },
    )


def build_mv_module_assembly(
    *,
    pieces: list[PersistenceComputationResult],
    overlaps: list[PersistenceComputationResult],
    max_homology_dim: int,
    check_naturality: bool = True,
) -> MVModuleAssemblyResult:
    """
    Build MV module-level block maps F_k for k=0..max_homology_dim.

    This does not yet construct kernel/cokernel modules. It does provide the
    scale-wise MV Betti curves through kernel/cokernel dimensions of F_k.
    """
    _validate_piece_overlap_counts(pieces, overlaps)
    _validate_same_schedule(pieces + overlaps)
    _validate_homology_dim(pieces + overlaps, max_homology_dim)

    block_maps = {}
    inclusion_cache: Dict[tuple[int, int, bool], Any] = {}

    for k in range(max_homology_dim + 1):
        block_maps[k] = build_mv_module_block_map(
            dim=k,
            pieces=pieces,
            overlaps=overlaps,
            check_naturality=check_naturality,
            inclusion_cache=inclusion_cache,
        )

    return MVModuleAssemblyResult(
        pieces=pieces,
        overlaps=overlaps,
        max_homology_dim=max_homology_dim,
        block_maps=block_maps,
        metadata={
            "kind": "mv_module_assembly",
        },
    )


def mv_module_betti_curves(
    *,
    pieces: list[PersistenceComputationResult],
    overlaps: list[PersistenceComputationResult],
    max_homology_dim: int,
    check_naturality: bool = True,
) -> Dict[int, np.ndarray]:
    """
    Convenience wrapper returning only Betti curves from module-level MV maps.
    """
    result = build_mv_module_assembly(
        pieces=pieces,
        overlaps=overlaps,
        max_homology_dim=max_homology_dim,
        check_naturality=check_naturality,
    )

    return result.betti_curves()
