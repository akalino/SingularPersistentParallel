"""
Objects to hold and track cover pieces.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

from src.data.pointcloud import PointCloud, PointCloudView


Cloud = Union[PointCloud, PointCloudView]


@dataclass
class IntervalCover:
    """
    container for original interval cover
    """
    epsilon: float
    width: float

    def intervals(self, values: np.ndarray) -> list[tuple[float, float]]:
        """
        Build consecutive intervals with overlap epsilon.

        Example:
            [a, a + width]
            [a + width - epsilon, a + 2*width - epsilon]
            ...
        """
        if self.width <= self.epsilon:
            raise ValueError("width must be larger than epsilon.")

        values = np.asarray(values, dtype=float)
        lo = values.min()
        hi = values.max()

        step = self.width - self.epsilon

        out = []
        left = lo

        while left <= hi:
            out.append((left, left + self.width))
            left += step

        return out

    def cover(self, cloud: Cloud, values: np.ndarray) -> list[np.ndarray]:
        """
        Return a list of global/local point indices for each interval.

        For PointCloud, indices refer to rows of cloud.X.
        For PointCloudView, indices refer to global rows of cloud.cloud.X.
        """
        pieces = []

        for left, right in self.intervals(values):
            local = np.where((values >= left) & (values <= right))[0]

            if isinstance(cloud, PointCloudView):
                pieces.append(cloud.indices[local])
            else:
                pieces.append(local)

        return pieces

    def overlaps(self, pieces: list[np.ndarray]) -> list[np.ndarray]:
        """
        Consecutive overlaps only.
        """
        return [
            np.intersect1d(pieces[i], pieces[i + 1])
            for i in range(len(pieces) - 1)
        ]


@dataclass
class ProjectionIntervalCover:
    """
    container for covers formed after 1-Lipschitz projection
    """
    projection: object
    epsilon: float
    width: float

    def cover(self, cloud: Cloud) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Return a list of global/local point indices for each interval.
        :param cloud: PointCloud object
        :return: tuple of indexed covers
        """
        values = self.projection.values(cloud)

        interval_cover = IntervalCover(
            epsilon=self.epsilon,
            width=self.width,
        )

        pieces = interval_cover.cover(cloud, values)
        overlaps = interval_cover.overlaps(pieces)

        return pieces, overlaps
