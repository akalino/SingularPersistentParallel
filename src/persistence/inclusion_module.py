"""
Inclusion-induced maps of persistence modules.

Given two persistence computations over the same epsilon schedule,

    source: H_k(source_eps0) -> H_k(source_eps1) -> ...
    target: H_k(target_eps0) -> H_k(target_eps1) -> ...

and chain-level inclusions at every scale,

    Rips_eps(source) -> Rips_eps(target),

this module builds the induced persistence-module map

    H_k(source) -> H_k(target).

Primary use case for Mayer-Vietoris:

    overlap_i -> piece_i
    overlap_i -> piece_{i+1}

This is the module-level analogue of fixed-scale induced_homology_map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np

from src.maps.inclusion import InclusionMap, build_inclusion_map
from src.maps.homology_map import induced_homology_map
from src.persistence.local import PersistenceComputationResult
from src.persistence.module import PersistenceModuleMap


@dataclass
class InclusionModuleMapResult:
    """
    Inclusion-induced persistence-module maps for all requested homology
    dimensions.

    maps[k] is a PersistenceModuleMap:

        H_k(source) -> H_k(target)
    """

    source: PersistenceComputationResult
    target: PersistenceComputationResult
    maps: Dict[int, PersistenceModuleMap]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def map(self, k: int) -> PersistenceModuleMap:
        """

        :param k: step in chain
        :return: map at that state of the chain
        """
        return self.maps[k]

    def summary(self) -> str:
        """

        :return: logging string for inclusion module
        """
        dims = sorted(self.maps)
        parts = [
            "InclusionModuleMapResult(",
            f"dims={dims}",
            f"num_scales={len(self.source.epsilons)}",
        ]

        for k in dims:
            m = self.maps[k]
            parts.append(f"k={k}: ranks={[m.rank_at(i) for i in range(m.source.num_scales)]}")

        parts.append(")")
        return ", ".join(parts)


def _same_epsilons(source: PersistenceComputationResult,
                   target: PersistenceComputationResult) -> bool:
    return np.array_equal(
        np.asarray(source.epsilons, dtype=float),
        np.asarray(target.epsilons, dtype=float),
    )


def _validate_persistence_computations(
    source: PersistenceComputationResult,
    target: PersistenceComputationResult,
) -> None:
    """
    Validate that two persistence computations can be compared scale-by-scale.
    """
    if not _same_epsilons(source, target):
        raise ValueError("Source and target persistence computations use different epsilon grids.")

    if source.max_homology_dim != target.max_homology_dim:
        raise ValueError(
            f"Source max_homology_dim={source.max_homology_dim} differs from "
            f"target max_homology_dim={target.max_homology_dim}."
        )

    if len(source.scale_data) != len(target.scale_data):
        raise ValueError("Source and target scale_data lengths differ.")




def _inclusion_cache_key(source_rips, target_rips, strict: bool) -> tuple[int, int, bool]:
    return id(source_rips), id(target_rips), bool(strict)


def _get_or_build_inclusion_map(
    source_rips,
    target_rips,
    *,
    strict: bool,
    inclusion_cache: Dict[tuple[int, int, bool], InclusionMap] | None = None,
) -> InclusionMap:
    key = _inclusion_cache_key(source_rips, target_rips, strict)

    if inclusion_cache is not None and key in inclusion_cache:
        return inclusion_cache[key]

    inclusion = build_inclusion_map(
        source=source_rips,
        target=target_rips,
        strict=strict,
    )

    if inclusion_cache is not None:
        inclusion_cache[key] = inclusion

    return inclusion


def build_inclusion_module_map_for_dim(
    source: PersistenceComputationResult,
    target: PersistenceComputationResult,
    *,
    dim: int,
    strict: bool = True,
    check_naturality: bool = True,
    metadata: Dict[str, Any] | None = None,
    inclusion_cache: Dict[tuple[int, int, bool], InclusionMap] | None = None,
) -> PersistenceModuleMap:
    """
    Build the inclusion-induced persistence-module map in one homology dimension.

    Args:
        source:
            Persistence computation on the smaller/local source object, e.g. an
            overlap.

        target:
            Persistence computation on the containing object, e.g. a piece.

        dim:
            Homology dimension.

        strict:
            Passed to build_inclusion_map. If True, require every source simplex
            to be present in the target complex at each scale.

        check_naturality:
            If True, verify that the resulting maps commute with the persistence
            structure maps.

    Returns:
        PersistenceModuleMap source.module(dim) -> target.module(dim).
    """
    _validate_persistence_computations(source, target)

    if dim < 0 or dim > source.max_homology_dim:
        raise ValueError(f"dim={dim} is outside computed range.")

    scale_maps = []

    for _, (source_scale, target_scale) in enumerate(zip(source.scale_data, target.scale_data)):
        inclusion = _get_or_build_inclusion_map(
            source_scale.rips,
            target_scale.rips,
            strict=strict,
            inclusion_cache=inclusion_cache,
        )

        hmap = induced_homology_map(
            inclusion=inclusion,
            source_basis=source_scale.bases[dim],
            target_basis=target_scale.bases[dim],
        )

        scale_maps.append(hmap.matrix)

    module_map = PersistenceModuleMap(
        source=source.module(dim),
        target=target.module(dim),
        maps=scale_maps,
        metadata={} if metadata is None else metadata,
    )

    if check_naturality and not module_map.check_naturality():
        raise ValueError(
            "Inclusion-induced module map failed naturality check. "
            "This usually means the scale maps, bases, or inclusions are inconsistent."
        )

    return module_map


def build_inclusion_module_maps(
    source: PersistenceComputationResult,
    target: PersistenceComputationResult,
    *,
    max_homology_dim: int | None = None,
    strict: bool = True,
    check_naturality: bool = True,
    metadata: Dict[str, Any] | None = None,
) -> InclusionModuleMapResult:
    """
    Build inclusion-induced persistence-module maps for dimensions 0..max_dim.

    Primary use:

        overlap persistence result -> piece persistence result
    """
    _validate_persistence_computations(source, target)

    if max_homology_dim is None:
        max_homology_dim = min(source.max_homology_dim, target.max_homology_dim)

    if max_homology_dim < 0:
        raise ValueError("max_homology_dim must be nonnegative.")

    if max_homology_dim > source.max_homology_dim or max_homology_dim > target.max_homology_dim:
        raise ValueError(
            f"Requested max_homology_dim={max_homology_dim}, but source/target only have "
            f"{source.max_homology_dim}/{target.max_homology_dim}."
        )

    maps = {}
    inclusion_cache: Dict[tuple[int, int, bool], InclusionMap] = {}

    for k in range(max_homology_dim + 1):
        maps[k] = build_inclusion_module_map_for_dim(
            source,
            target,
            dim=k,
            strict=strict,
            check_naturality=check_naturality,
            metadata={
                **({} if metadata is None else metadata),
                "dim": k,
            },
            inclusion_cache=inclusion_cache,
        )

    return InclusionModuleMapResult(
        source=source,
        target=target,
        maps=maps,
        metadata={} if metadata is None else metadata,
    )
