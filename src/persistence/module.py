"""
Main persistence module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

import numpy as np

from src.algebra import f2
from src.persistence.barcode import barcode_from_module
from src.persistence.quotient import cokernel_module, kernel_module


# Helpers

def _as_f2_matrix(a) -> np.ndarray:
    """
    Convert input to a dense F_2 matrix.
    """
    a = f2.as_uint8_mod2(a)

    if a.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {a.shape}.")

    return a


def _zero_matrix(rows: int, cols: int) -> np.ndarray:
    return np.zeros((int(rows), int(cols)), dtype=np.uint8)


def _same_epsilons(a: np.ndarray, b: np.ndarray) -> bool:
    return np.array_equal(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
    )


def block_diag_f2(matrices: Iterable[np.ndarray]) -> np.ndarray:
    """
    Dense block diagonal matrix over F_2.

    Args:
        matrices:
            Iterable of matrices A_i.

    Returns:
        block diagonal matrix diag(A_0, A_1, ...).
    """
    mats = [_as_f2_matrix(a) for a in matrices]

    if len(mats) == 0:
        return _zero_matrix(0, 0)

    total_rows = sum(a.shape[0] for a in mats)
    total_cols = sum(a.shape[1] for a in mats)

    out = _zero_matrix(total_rows, total_cols)

    r = 0
    c = 0

    for a in mats:
        rows, cols = a.shape
        out[r:r + rows, c:c + cols] = a
        r += rows
        c += cols

    return out



@dataclass
class PersistenceModule:
    """
    Finite persistence module sampled on a fixed epsilon grid.
    Persistence is a diagram of homology groups across filtration stages,
    with maps induced by inclusions of stages.
    For a metric space, this used VR stages X_epsilon; simplexes appear when
    pairwise distances are at most epsilon.
    """
    dim: int
    epsilons: np.ndarray
    vector_dims: np.ndarray
    maps: list[np.ndarray]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.epsilons = np.asarray(self.epsilons, dtype=float)
        self.vector_dims = np.asarray(self.vector_dims, dtype=int)
        self.maps = [_as_f2_matrix(A) for A in self.maps]

        if self.epsilons.ndim != 1:
            raise ValueError("epsilons must be one-dimensional.")

        if self.vector_dims.ndim != 1:
            raise ValueError("vector_dims must be one-dimensional.")

        if len(self.epsilons) == 0:
            raise ValueError("A persistence module needs at least one scale.")

        if len(self.vector_dims) != len(self.epsilons):
            raise ValueError(
                f"vector_dims length {len(self.vector_dims)} must equal "
                f"number of epsilons {len(self.epsilons)}."
            )

        if np.any(~np.isfinite(self.epsilons)):
            raise ValueError("epsilons contain non-finite values.")

        if np.any(np.diff(self.epsilons) < 0):
            raise ValueError("epsilons must be sorted increasingly.")

        if np.any(self.vector_dims < 0):
            raise ValueError("vector_dims must be nonnegative.")

        expected_num_maps = max(0, len(self.epsilons) - 1)

        if len(self.maps) != expected_num_maps:
            raise ValueError(
                f"Expected {expected_num_maps} structure maps, got {len(self.maps)}."
            )

        for i, a in enumerate(self.maps):
            expected_shape = (
                int(self.vector_dims[i + 1]),
                int(self.vector_dims[i]),
            )

            if a.shape != expected_shape:
                raise ValueError(
                    f"Structure map {i} has shape {a.shape}, expected {expected_shape}."
                )

    @property
    def num_scales(self) -> int:
        """

        :return: number of eps scales used
        """
        return len(self.epsilons)

    def vector_dim(self, i: int) -> int:
        """

        :param i: index
        :return: dimension at i
        """
        return int(self.vector_dims[i])

    def structure_map(self, i: int) -> np.ndarray:
        """
        Return map V_i -> V_{i+1}.
        :param i: ith index in chain.
        :return: map ndarray.
        """
        return self.maps[i]

    def beta_curve(self) -> np.ndarray:
        """
        Dim of vector spaces across scales.
        :return: array ov vector dims.
        """
        return self.vector_dims.copy()

    def rank_curve(self) -> np.ndarray:
        """
        Ranks in order of structure maps.
        This is a step up from the Betti curves in the fn above.
        :return: array of ranks in the chain.
        """
        return np.asarray([f2.rank(a) for a in self.maps], dtype=int)

    def barcode(self, **kwargs):
        """
        Return the interval decomposition of this finite-grid persistence module.

        This uses the rank-invariant/Möbius-inversion implementation in
        src.persistence.barcode.  The local import avoids a circular import at
        module load time.
        """
        return barcode_from_module(self, **kwargs)

    def summary(self) -> str:
        """

        :return: persistence module summary string
        """
        return (
            f"PersistenceModule(dim={self.dim}, "
            f"num_scales={self.num_scales}, "
            f"eps_min={self.epsilons[0]:.6g}, "
            f"eps_max={self.epsilons[-1]:.6g}, "
            f"vector_dims={self.vector_dims.tolist()})"
        )


@dataclass
class PersistenceModuleMap:
    """
    This relates to Figure 3, building maps f_n between direct sums of
    local persistence modules.
    This then computes Plus, Ker, Coker at the module level,
    which is then fed into MV?
    Specifically, page 7 states "A map of persistence modules
    h: F → G is a natural transformation between
    F and G as functors, so it is clear what the kernel K and cokernel C of h are in
    the abelian category of the persistence modules over the p.i.d. R. For example,
    each R-homomorphism hε : Fε → Gε has a kernel Kε. There are R-homomorphisms
    Kε → Kε
    0 induced from the structure maps of F, and this structure altogether gives
    a persistence module K which is the kernel of h.
    There is also the evident direct sum construction generated by taking direct sums
    of individual modules at each stage ε and inducing the natural maps between these
    products as colimits in the module category."
    # hit my math limit hard - commutative diagrams I think. Block maps be block maps.
    But computationally, we're building maps between persistence modules.
    """
    source: PersistenceModule
    target: PersistenceModule
    maps: list[np.ndarray]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.source.dim != self.target.dim:
            raise ValueError(
                f"Source dim {self.source.dim} != target dim {self.target.dim}."
            )

        if not _same_epsilons(self.source.epsilons, self.target.epsilons):
            raise ValueError("Source and target modules must use the same epsilon grid.")

        self.maps = [_as_f2_matrix(a) for a in self.maps]

        if len(self.maps) != self.source.num_scales:
            raise ValueError(
                f"Expected one map per scale, got {len(self.maps)} maps "
                f"for {self.source.num_scales} scales."
            )

        for i, a in enumerate(self.maps):
            expected_shape = (
                int(self.target.vector_dims[i]),
                int(self.source.vector_dims[i]),
            )

            if a.shape != expected_shape:
                raise ValueError(
                    f"Module map at scale {i} has shape {a.shape}, expected {expected_shape}."
                )

    @property
    def dim(self) -> int:
        return self.source.dim

    @property
    def epsilons(self) -> np.ndarray:
        return self.source.epsilons

    def map_at(self, i: int) -> np.ndarray:
        return self.maps[i]

    def rank_at(self, i: int) -> int:
        return f2.rank(self.maps[i])

    def kernel_dim_at(self, i: int) -> int:
        """
        Dimension of ker(F_i).
        """
        return int(self.source.vector_dims[i]) - self.rank_at(i)

    def cokernel_dim_at(self, i: int) -> int:
        """
        Dimension of coker(F_i).
        """
        return int(self.target.vector_dims[i]) - self.rank_at(i)

    def kernel_dim_curve(self) -> np.ndarray:
        return np.asarray(
            [self.kernel_dim_at(i) for i in range(self.source.num_scales)],
            dtype=int,
        )

    def cokernel_dim_curve(self) -> np.ndarray:
        return np.asarray(
            [self.cokernel_dim_at(i) for i in range(self.source.num_scales)],
            dtype=int,
        )

    def kernel_module(self, **kwargs) -> PersistenceModule:
        """Return the persistence-module kernel of this natural transformation."""
        return kernel_module(self, **kwargs)

    def cokernel_module(self, **kwargs) -> PersistenceModule:
        """Return the persistence-module cokernel of this natural transformation."""
        return cokernel_module(self, **kwargs)

    def check_naturality(self) -> bool:
        """
        Check the commutative squares:

            source_i ----F_i----> target_i
               |                   |
               v                   v
            source_{i+1} --F_{i+1}-> target_{i+1}

        Algebraically:

            target_structure_i @ F_i == F_{i+1} @ source_structure_i

        over F_2.

        This is the defining condition for a map of persistence modules.
        """
        for i in range(self.source.num_scales - 1):
            left = self.target.structure_map(i) @ self.map_at(i)
            right = self.map_at(i + 1) @ self.source.structure_map(i)

            left = f2.as_uint8_mod2(left)
            right = f2.as_uint8_mod2(right)

            if not np.array_equal(left, right):
                return False

        return True

    def summary(self) -> str:
        return (
            f"PersistenceModuleMap(dim={self.dim}, "
            f"num_scales={self.source.num_scales}, "
            f"kernel_dims={self.kernel_dim_curve().tolist()}, "
            f"cokernel_dims={self.cokernel_dim_curve().tolist()})"
        )


def zero_module(
    dim: int,
    epsilons: np.ndarray,
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> PersistenceModule:
    epsilons = np.asarray(epsilons, dtype=float)
    vector_dims = np.zeros(len(epsilons), dtype=int)

    maps = [
        _zero_matrix(0, 0)
        for _ in range(max(0, len(epsilons) - 1))
    ]

    return PersistenceModule(
        dim=dim,
        epsilons=epsilons,
        vector_dims=vector_dims,
        maps=maps,
        metadata={} if metadata is None else metadata,
    )


def direct_sum_modules(
    modules: list[PersistenceModule],
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> PersistenceModule:
    if len(modules) == 0:
        raise ValueError("Need at least one module for direct sum.")

    dim = modules[0].dim
    epsilons = modules[0].epsilons

    for module in modules:
        if module.dim != dim:
            raise ValueError("All modules must have the same homology dimension.")

        if not _same_epsilons(module.epsilons, epsilons):
            raise ValueError("All modules must use the same epsilon grid.")

    vector_dims = np.sum(
        [module.vector_dims for module in modules],
        axis=0,
    ).astype(int)

    maps = []

    for i in range(len(epsilons) - 1):
        maps.append(
            block_diag_f2([module.structure_map(i) for module in modules])
        )

    return PersistenceModule(
        dim=dim,
        epsilons=epsilons,
        vector_dims=vector_dims,
        maps=maps,
        metadata={} if metadata is None else metadata,
    )

def direct_sum_module_maps(
    module_maps: list[PersistenceModuleMap],
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> PersistenceModuleMap:
    """
    Direct sum of maps of persistence modules.

    If F_i: A_i -> B_i, this builds

        ⊕F_i : ⊕A_i -> ⊕B_i.
    """
    if len(module_maps) == 0:
        raise ValueError("Need at least one module map for direct sum.")

    sources = [m.source for m in module_maps]
    targets = [m.target for m in module_maps]

    source_sum = direct_sum_modules(
        sources,
        metadata={"source": "direct_sum_sources"},
    )
    target_sum = direct_sum_modules(
        targets,
        metadata={"source": "direct_sum_targets"},
    )

    maps = []

    for i in range(source_sum.num_scales):
        maps.append(
            block_diag_f2([m.map_at(i) for m in module_maps])
        )

    out = PersistenceModuleMap(
        source=source_sum,
        target=target_sum,
        maps=maps,
        metadata={} if metadata is None else metadata,
    )

    if not out.check_naturality():
        raise ValueError("Direct-sum module map failed naturality check.")

    return out


def identity_module_map(module: PersistenceModule) -> PersistenceModuleMap:
    """
    Identity map of a persistence module.
    """
    maps = [
        np.eye(int(dim), dtype=np.uint8)
        for dim in module.vector_dims
    ]

    return PersistenceModuleMap(
        source=module,
        target=module,
        maps=maps,
        metadata={"kind": "identity"},
    )


def zero_module_map(
    source: PersistenceModule,
    target: PersistenceModule,
) -> PersistenceModuleMap:
    """
    Zero map source -> target.
    """
    if source.dim != target.dim:
        raise ValueError("Source and target dimensions must agree.")

    if not _same_epsilons(source.epsilons, target.epsilons):
        raise ValueError("Source and target epsilon grids must agree.")

    maps = [
        _zero_matrix(target.vector_dim(i), source.vector_dim(i))
        for i in range(source.num_scales)
    ]

    return PersistenceModuleMap(
        source=source,
        target=target,
        maps=maps,
        metadata={"kind": "zero"},
    )
