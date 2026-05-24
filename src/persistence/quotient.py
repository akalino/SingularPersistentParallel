"""
Kernel and cokernel persistence modules for maps of finite persistence modules.

For a natural transformation F: A -> B over the finite epsilon grid, the kernel
and cokernel are computed object-wise and the structure maps are induced from A
and B.  All linear algebra is over F_2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.algebra import f2
from src.persistence.module import PersistenceModule, PersistenceModuleMap


@dataclass
class QuotientBasisData:
    """
    Basis data for one object-wise quotient V / S.

    subspace_basis spans S in V. quotient_basis gives representatives for a
    complement Q so that [subspace_basis | quotient_basis] spans V.
    """

    subspace_basis: np.ndarray
    quotient_basis: np.ndarray
    combined_basis: np.ndarray

    @property
    def quotient_dim(self) -> int:
        return int(self.quotient_basis.shape[1])

    @property
    def subspace_dim(self) -> int:
        return int(self.subspace_basis.shape[1])


def _independent_columns(columns: np.ndarray, ambient_dim: int) -> np.ndarray:
    a = f2.as_uint8_mod2(columns)

    if a.ndim != 2:
        raise ValueError(f"Expected 2D columns matrix, got shape {a.shape}.")

    if a.shape[0] != ambient_dim:
        raise ValueError(
            f"Columns have {a.shape[0]} rows but ambient_dim={ambient_dim}."
        )

    if a.shape[1] == 0:
        return np.zeros((ambient_dim, 0), dtype=np.uint8)

    return f2.image_basis(a)


def complement_basis(ambient_dim: int, subspace_basis: np.ndarray) -> QuotientBasisData:
    """
    Extend a subspace basis to a basis of F_2^ambient_dim using standard vectors.

    Returns representatives of a quotient basis for F_2^ambient_dim / S.
    """
    ambient_dim = int(ambient_dim)
    if ambient_dim < 0:
        raise ValueError("ambient_dim must be nonnegative.")

    s = _independent_columns(subspace_basis, ambient_dim)
    current = s.copy()
    complement: list[np.ndarray] = []
    current_rank = f2.rank(current) if current.size else 0

    for j in range(ambient_dim):
        if current_rank == ambient_dim:
            break

        e = np.zeros((ambient_dim, 1), dtype=np.uint8)
        e[j, 0] = 1
        candidate = np.hstack([current, e]) if current.shape[1] else e
        candidate_rank = f2.rank(candidate)

        if candidate_rank > current_rank:
            complement.append(e)
            current = candidate
            current_rank = candidate_rank

    if current_rank != ambient_dim:
        raise ValueError(
            f"Failed to extend subspace basis to ambient dimension {ambient_dim}."
        )

    if complement:
        q = np.hstack(complement).astype(np.uint8)
    else:
        q = np.zeros((ambient_dim, 0), dtype=np.uint8)

    combined = np.hstack([s, q]) if (s.shape[1] or
                                     q.shape[1]) else np.zeros((ambient_dim, 0),
                                                               dtype=np.uint8)

    return QuotientBasisData(
        subspace_basis=s,
        quotient_basis=q,
        combined_basis=combined,
    )


def _zero_matrix(rows: int, cols: int) -> np.ndarray:
    return np.zeros((int(rows), int(cols)), dtype=np.uint8)


def kernel_module(
    module_map: PersistenceModuleMap,
    *,
    dim: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> PersistenceModule:
    """
    Build the persistence module ker(module_map).

    The object at scale i is ker(F_i) as a subspace of source_i.  The structure
    maps are induced by the source module's structure maps.
    """
    source = module_map.source
    epsilons = source.epsilons

    kernel_bases = [
        f2.kernel_basis(module_map.map_at(i))
        for i in range(source.num_scales)
    ]

    vector_dims = np.asarray([K.shape[1] for K in kernel_bases], dtype=int)
    maps: list[np.ndarray] = []

    for i in range(source.num_scales - 1):
        k_i = kernel_bases[i]
        k_next = kernel_bases[i + 1]

        if k_i.shape[1] == 0:
            maps.append(_zero_matrix(k_next.shape[1], 0))
            continue

        pushed = f2.as_uint8_mod2(source.structure_map(i) @ k_i)
        coords = f2.solve_coordinates(k_next, pushed)
        maps.append(coords)

    return PersistenceModule(
        dim=source.dim if dim is None else int(dim),
        epsilons=epsilons,
        vector_dims=vector_dims,
        maps=maps,
        metadata={
            "kind": "kernel_module",
            **({} if metadata is None else metadata),
        },
    )


def cokernel_module(
    module_map: PersistenceModuleMap,
    *,
    dim: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> PersistenceModule:
    """
    Build the persistence module coker(module_map).

    The object at scale i is target_i / im(F_i).  Quotient representatives are
    chosen by extending im(F_i) to a basis of target_i.
    """
    target = module_map.target
    epsilons = target.epsilons

    quotient_data = [
        complement_basis(
            int(target.vector_dims[i]),
            f2.image_basis(module_map.map_at(i)),
        )
        for i in range(target.num_scales)
    ]

    vector_dims = np.asarray([q.quotient_dim for q in quotient_data], dtype=int)
    maps: list[np.ndarray] = []

    for i in range(target.num_scales - 1):
        q_i = quotient_data[i]
        q_next = quotient_data[i + 1]

        if q_i.quotient_dim == 0:
            maps.append(_zero_matrix(q_next.quotient_dim, 0))
            continue

        pushed = f2.as_uint8_mod2(target.structure_map(i) @ q_i.quotient_basis)
        coords = f2.solve_coordinates(q_next.combined_basis, pushed)
        quotient_coords = coords[q_next.subspace_dim:, :]
        maps.append(f2.as_uint8_mod2(quotient_coords))

    return PersistenceModule(
        dim=target.dim if dim is None else int(dim),
        epsilons=epsilons,
        vector_dims=vector_dims,
        maps=maps,
        metadata={
            "kind": "cokernel_module",
            **({} if metadata is None else metadata),
        },
    )


def relabel_module_dim(
    module: PersistenceModule,
    dim: int,
    *,
    metadata: dict[str, Any] | None = None,
) -> PersistenceModule:
    """
    Return the same persistence module with a different homological label.

    This is used in the Mayer--Vietoris long exact sequence: ker(F_{k-1}) is a
    vector-space persistence module contributing to H_k of the union.
    """
    return PersistenceModule(
        dim=int(dim),
        epsilons=module.epsilons.copy(),
        vector_dims=module.vector_dims.copy(),
        maps=[A.copy() for A in module.maps],
        metadata={
            **dict(module.metadata),
            "relabelled_from_dim": int(module.dim),
            **({} if metadata is None else metadata),
        },
    )
