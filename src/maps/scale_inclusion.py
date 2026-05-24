"""
Scale inclusion map functions.
These take a source Rips at a smaller epsilon
and map to a target Rips at a larger epsilon
for the same set of points.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.complexes.homology_basis import HomologyBasis
from src.complexes.rips import RipsComplex
from src.maps.homology_map import HomologyMap, induced_homology_map
from src.maps.inclusion import build_inclusion_map, InclusionMap


@dataclass
class ScaleInclusionMap:
    """
    maps for inclusions from source and target Rips
    """
    source_rips: RipsComplex
    target_rips: RipsComplex
    inclusion: InclusionMap

    @property
    def source_epsilon(self) -> float:
        """
        scale for source Rips
        :return: source eps
        """
        return float(self.source_rips.epsilon)

    @property
    def target_epsilon(self) -> float:
        """
        scale for target Rips
        :return: target eps
        """
        return float(self.target_rips.epsilon)

    def matrix(self, k: int):
        """
        Chaim map C_k(source) -> C_k(target)
        :param k: index of the chain.
        :return: Inclusion matrix.
        """
        return self.inclusion.matrix(k)


def _vertex_set(rips: RipsComplex) -> set[int]:
    """
    Get the global vertex labels.
    :param rips: input complex.
    :return: integer ids of vertices in complex.
    """
    return {
        int(simplex.vertices[0]) for simplex in rips.simplices.get(0, [])
    }


def validate_scale_inclusion_map(source: RipsComplex, target: RipsComplex,
                                 *, require_same_vertices: bool = True) -> None:
    """
    Validate that source can be included in target.

    :param source: source Rips.
    :param target: target Rips.
    :param require_same_vertices: require the same vertex set.
    :return: none, performs validations or raises errors.[
    """
    if source.epsilon > target.epsilon:
        raise ValueError("Scale inclusion requires source epsilon "
                         "to be smaller than target epsilon.")

    if source.max_dim > target.max_dim:
        raise ValueError("Scale inclusion requires source max_dim "
                         "to be smaller than target max_dim.")

    source_vertices = _vertex_set(source)
    target_vertices = _vertex_set(target)

    if require_same_vertices:
        if source_vertices != target_vertices:
            raise ValueError("Scale inclusion specified source and "
                             "target must have same vertex sets.")
    else:
        if not source_vertices.issubset(target_vertices):
            raise ValueError("Scale inclusion requires source "
                             "vertices to be subset of target vertices.")


def build_scale_inclusion_map(
        source_rips: RipsComplex,  # smaller epsilon
        target_rips: RipsComplex,  # larger epsilon
        strict: bool = True,
        require_same_vertices: bool = True
) -> ScaleInclusionMap:
    """
    Build chain-level scale inclusion maps.

    :param source_rips: source Rips.
    :param target_rips: target Rips.
    :param strict: strict inclusions.
    :param require_same_vertices: require the same vertex set.
    :return: ScaleInclusionMap, as a matrix.
    """
    validate_scale_inclusion_map(source_rips,
                                 target_rips,
                                 require_same_vertices=require_same_vertices)
    inclusion = build_inclusion_map(source_rips,
                                    target_rips,
                                    strict=strict)
    return ScaleInclusionMap(source_rips=source_rips,
                             target_rips=target_rips,
                             inclusion=inclusion)


def induced_scale_homology_map(
        scale_inclusion: ScaleInclusionMap,
        source_basis: HomologyBasis,
        target_basis: HomologyBasis
) -> HomologyMap:
    """
    Compute induced map on homology for a scale inclusion.

    :param scale_inclusion: Scale inclusion.
    :param source_basis: Source basis.
    :param target_basis: Target basis.
    :return: HomologyMap.
    """
    return induced_homology_map(inclusion=scale_inclusion,
                                source_basis=source_basis,
                                target_basis=target_basis)


def scale_inclusion_commutes_with_boundaries(
    scale_inclusion: ScaleInclusionMap,
    source_boundaries,
    target_boundaries,
    k: int,
) -> bool:
    """
    Check the chain-map identity over F_2.
    """
    if k <= 0:
        raise ValueError("Boundary commutation check "
                         "requires k >= 1.")

    d_source = source_boundaries.matrix(k)
    d_target = target_boundaries.matrix(k)

    f_k = scale_inclusion.matrix(k)
    f_prev = scale_inclusion.matrix(k - 1)

    left = d_target @ f_k
    right = f_prev @ d_source

    left = left.toarray() if hasattr(left, "toarray") else left
    right = right.toarray() if hasattr(right, "toarray") else right

    return np.array_equal(
        np.asarray(left, dtype=np.uint8) % 2,
        np.asarray(right, dtype=np.uint8) % 2,
    )
