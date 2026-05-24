"""
Dataclass for storing point clouds.
The idea is to have a general point cloud, but generate
'views' from a global index of all the points (each point gets an identifier)
so that inclusion maps between the overlaps are simple to track.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PointCloud:
    """
    container for point clouds
    """
    x: np.ndarray
    metric: str = "euclidean"
    point_ids: np.ndarray | None = None

    def __post_init__(self):
        """

        :return: None, checks cloud has right dimensions
        """
        self.x = np.asarray(self.x, dtype=float)
        if self.x.ndim != 2:
            raise ValueError("PointCloud data must have shape (n, d).")

    @property
    def n(self) -> int:
        """

        :return: number of points in cloud
        """
        return self.x.shape[0]

    @property
    def d(self) -> int:
        """

        :return: dimension of cloud
        """
        return self.x.shape[1]

    def subset(self, indices: np.ndarray) -> "PointCloudView":
        """

        :param indices: indices to slice on
        :return: sliced point cloud object
        """
        return PointCloudView(self, np.asarray(indices, dtype=int))


@dataclass
class PointCloudView:
    """
    container for point cloud restricted to particular indices
    for ease of slicing to cover widths
    """
    parent: PointCloud
    indices: np.ndarray

    @property
    def x(self) -> np.ndarray:
        """

        :return: fetched subset
        """
        return self.parent.x[self.indices]

    @property
    def n(self) -> int:
        """

        :return: length of index that was sliced on
        """
        return len(self.indices)

    @property
    def d(self) -> int:
        """

        :return: dimension stays the same for a slice
        """
        return self.parent.d
