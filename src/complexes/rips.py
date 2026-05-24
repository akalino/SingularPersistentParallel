"""
Build VR complex using Gudhi for now, later swap to Ripser++, though it
might not return the structure needed to make the whole repo consistent.
For instance, the SimplexTree is critical in the construction.

This script covers:
  - build the local Rips on PointCloud or PointCloudView
  - preserve global point index for inclusion maps later on
  - generate simplices grouped by their dimension
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Union

import numpy as np
import gudhi as gd

from src.data.pointcloud import PointCloud, PointCloudView


Cloud = Union[PointCloud, PointCloudView]

@dataclass(frozen=True)
class Simplex:
    """
    container for simplices
    """
    vertices: Tuple[int, ...]
    filtration: float

    @property
    def dim(self) -> int:
        """

        :return: dimension less 1
        """
        return len(self.vertices) - 1


@dataclass
class RipsComplex:
    """
    container for each Rips complex
    """
    cloud: Cloud
    epsilon: float
    max_dim: int
    simplex_tree: gd.SimplexTree
    simplices: Dict[int, List[Simplex]]

    def num_simplices(self) -> int:
        """

        :return: number of simplices
        """
        return sum(len(v) for v in self.simplices.values())

    def num_simplices_by_dim(self) -> Dict[int, int]:
        """

        :return: dict of num simplices by dimension
        """
        return {dim: len(sx) for dim, sx in self.simplices.items()}

    def summary(self) -> str:
        """

        :return: summary string for Rips logging
        """
        counts = self.num_simplices_by_dim()
        parts = [f"dim {dim}: {count}" for dim, count in sorted(counts.items())]
        return (
                f"RipsComplex(n={self.cloud.n}, epsilon={self.epsilon}, "
                f"max_dim={self.max_dim}, simplices={{" + ", ".join(parts) + "}})"
        )


def global_indices(cloud: Cloud) -> np.ndarray:
    """
    Return global point index for tracking.
    If PointCloud, local index i maps to global index i.
    If PointCloudView, local index i maps to global index cloud.indices[i].

    :param cloud: PointCloud or PointCloudView.
    :return: array of indices.
    """
    if isinstance(cloud, PointCloudView):
        return cloud.indices
    return np.arange(cloud.n, dtype=int)


def build_rips_complex(cloud: Cloud, epsilon: float, max_dim: int) -> RipsComplex:
    """
    Build the VR complex up to max_dim, epsilon is edge length.
    GUDHI uses local vertex labels 0, ..., m - 1. We convert exported simplices
    back to global point indices so that different local complexes can later be
    compared and connected by inclusion maps.

    :param cloud: PointCloud or PointCloudView.
    :param epsilon: edge length for complex creation.
    :param max_dim: max homology dim.
    :return: RipsComplex object.
    """
    x = cloud.x
    g_ids = global_indices(cloud)

    rips = gd.RipsComplex(points=x, max_edge_length=epsilon)
    simplex_tree = rips.create_simplex_tree(max_dimension=max_dim)
    simplices: Dict[int, List[Simplex]] = {dim: [] for dim in range(max_dim + 1)}
    for local_v, filtration in simplex_tree.get_filtration():
        dim = len(local_v) - 1
        if dim > max_dim:
            continue
        global_vertices = tuple(sorted(int(g_ids[i]) for i in local_v))
        simplices[dim].append(Simplex(vertices=global_vertices, filtration=float(filtration)))

    for dim in simplices:
        simplices[dim].sort(key=lambda sx: (sx.filtration, sx.vertices))

    return RipsComplex(cloud=cloud, epsilon=epsilon, max_dim=max_dim,
                       simplex_tree=simplex_tree, simplices=simplices)
