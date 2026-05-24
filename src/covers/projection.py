"""
Avoid initially slicing all d-dimensions, instead do
some lower dimensional projections:
  - coordinate projection
  - PCA
  - random projection
  - landmark distances
  - density: knn or local density estimate

All projection classes expose values(cloud: PointCloud) -> np.ndarray.
They are scalar filters X -> R, so they can be used by ProjectionIntervalCover.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from src.data.pointcloud import PointCloud


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    """
    Unit norms

    :param vector: input vector
    :return: normed vector
    """
    v = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(v)
    if norm <= 0:
        raise ValueError("Projection vector must be nonzero")
    return v / norm


@dataclass
class CoordinateProjection:
    """
    projection to a j coordinate system
    """
    j: int
    name: str = "coord"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """
        restrict cloud to j dimensions
        :param cloud: PointCloud
        :return: matrix of restricted cloud
        """
        if self.j < 0 or self.j >= cloud.x.shape[1]:
            raise ValueError(
                f"Coordinate index j={self.j} is out of bounds for dimension {cloud.x.shape[1]}"
            )
        return cloud.x[:, self.j]


@dataclass
class LinearProjection:
    """
    Project cloud to normed vector.
    """
    vector: np.ndarray
    name: str = "linear"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """
        Project to all norms
        :param cloud: PointCloud
        :return: normed point cloud
        """
        v = _unit_vector(self.vector)
        if v.shape[0] != cloud.x.shape[1]:
            raise ValueError(
                f"Projection vector has dimension {v.shape[0]}, "
                f"but cloud has dimension {cloud.x.shape[1]}"
            )
        return cloud.x @ v


@dataclass
class RandomProjection:
    """
    Randomly project to a lower dimension
    """
    vector: np.ndarray
    name: str = "random"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: randomly projected point cloud
        """
        r = _unit_vector(self.vector)
        if r.shape[0] != cloud.x.shape[1]:
            raise ValueError(
                f"Projection vector has dimension {r.shape[0]}, "
                f"but cloud has dimension {cloud.x.shape[1]}"
            )
        return cloud.x @ r


@dataclass
class PCAProjection:
    """
    PCA projection
    """
    component: int = 0
    name: str = "pca"

    def fit(self, cloud: PointCloud):
        """

        :param cloud: PointCloud
        :return: PCA projected point cloud
        """
        if cloud.n == 0:
            raise ValueError("Cannot fit PCAProjection on an empty cloud")
        if self.component < 0:
            raise ValueError("PCA component must be nonnegative")
        n_components = min(self.component + 1, cloud.x.shape[1], cloud.n)
        if self.component >= n_components:
            raise ValueError(
                f"PCA component {self.component} is unavailable for cloud shape {cloud.x.shape}"
            )
        pca = PCA(n_components=n_components)
        pca.fit(cloud.x)
        self.pca_ = pca
        return self

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: cloud projected to principle components
        """
        if not hasattr(self, "pca_"):
            self.fit(cloud)
        projected = self.pca_.transform(cloud.x)
        return projected[:, self.component]


@dataclass
class LandmarkDistanceProjection:
    """
    Scalar filter f(x) = ||x - landmark|| for a single landmark vector.
    """
    landmarks: np.ndarray
    name: str = "landmarks"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: landmark projected point cloud
        """
        landmark = np.asarray(self.landmarks, dtype=float)
        if landmark.ndim != 1:
            raise ValueError(
                "LandmarkDistanceProjection expects a single landmark vector. "
                "Use DistanceToReferenceSetProjection for multiple landmarks."
            )
        if landmark.shape[0] != cloud.x.shape[1]:
            raise ValueError(
                f"Landmark has dimension {landmark.shape[0]}, "
                f"but cloud has dimension {cloud.x.shape[1]}"
            )
        return np.linalg.norm(cloud.x - landmark, axis=1)


@dataclass
class DensityProjection:
    """
    Backward-compatible density/local-scale projection.

    Returns distance to the k-th nearest neighbor. Larger values indicate locally
    sparser regions. Kept because existing experiments may import DensityProjection.
    """
    k: int
    name: str = "density"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: density projected point cloud
        """
        if cloud.n <= 1:
            raise ValueError("Need at least two points in the cloud to run kNN")
        k_eff = min(int(self.k), cloud.n - 1)
        n_brs = NearestNeighbors(n_neighbors=k_eff + 1).fit(cloud.x)
        distances, _ = n_brs.kneighbors(cloud.x)
        return distances[:, k_eff]


@dataclass
class FarthestPointDistanceProjection:
    """
    Pick a landmark by maximizing projection onto a supplied direction, then
    return distance to that landmark.

    This is compatible with experiments/run_mv_barcode_sweep.py, which constructs
    this class with a random vector.
    """
    vector: np.ndarray
    name: str = "furthest"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: distance to landmark projection cloud
        """
        if cloud.n == 0:
            raise ValueError("Cannot run FarthestPointDistanceProjection on an empty cloud")
        v = _unit_vector(self.vector)
        if v.shape[0] != cloud.x.shape[1]:
            raise ValueError(
                f"Projection vector has dimension {v.shape[0]}, "
                f"but cloud has dimension {cloud.x.shape[1]}"
            )
        scores = cloud.x @ v
        landmark_index = int(np.argmax(scores))
        landmark = cloud.x[landmark_index]
        return np.linalg.norm(cloud.x - landmark, axis=1)


@dataclass
class CentroidDistanceProjection:
    """
    Scalar filter f(x) = ||x - mean(X)||.
    """
    name: str = "centroid_distance"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: centroid distance projected cloud
        """
        if cloud.n == 0:
            raise ValueError("Cannot run CentroidDistanceProjection on an empty cloud")
        center = np.mean(cloud.x, axis=0)
        return np.linalg.norm(cloud.x - center, axis=1)


@dataclass
class MedoidDistanceProjection:
    """
    Scalar filter f(x) = ||x - m|| where m is the data point closest to the centroid.

    This is an O(n d) approximate medoid suitable for sweeps.
    """
    name: str = "medoid_distance"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: medoid distance projected cloud
        """
        if cloud.n == 0:
            raise ValueError("Cannot run MedoidDistanceProjection on an empty cloud")
        center = np.mean(cloud.x, axis=0)
        distances_to_center = np.linalg.norm(cloud.x - center, axis=1)
        medoid_index = int(np.argmin(distances_to_center))
        medoid = cloud.x[medoid_index]
        return np.linalg.norm(cloud.x - medoid, axis=1)


@dataclass
class MeanKNNDistanceProjection:
    """
    Scalar filter given by mean distance to the k nearest neighbors.

    Larger values indicate sparser or more outlying points; smaller values indicate
    dense/collapsed regions.
    """
    k: int = 16
    name: str = "mean_knn_distance"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: average knn projection
        """
        if cloud.n <= 1:
            raise ValueError("Need at least two points to run MeanKNNDistanceProjection")
        k_eff = min(int(self.k), cloud.n - 1)
        n_brs = NearestNeighbors(n_neighbors=k_eff + 1).fit(cloud.x)
        distances, _ = n_brs.kneighbors(cloud.x)
        return distances[:, 1:].mean(axis=1)


@dataclass
class KthNeighborDistanceProjection:
    """
    Scalar filter given by distance to the k-th nearest neighbor.

    This is an explicit alias for the local-scale behavior of DensityProjection.
    """
    k: int = 16
    name: str = "kth_neighbor_distance"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: projection to central k-th nearest neighbor cloud
        """
        if cloud.n <= 1:
            raise ValueError("Need at least two points to run KthNeighborDistanceProjection")
        k_eff = min(int(self.k), cloud.n - 1)
        n_brs = NearestNeighbors(n_neighbors=k_eff + 1).fit(cloud.x)
        distances, _ = n_brs.kneighbors(cloud.x)
        return distances[:, k_eff]


@dataclass
class DistanceToReferenceSetProjection:
    """
    Scalar filter f(x) = min_z ||x - z|| over a supplied reference set.
    """
    reference_points: np.ndarray
    name: str = "distance_to_reference_set"

    def values(self, cloud: PointCloud) -> np.ndarray:
        """

        :param cloud: PointCloud
        :return: projection to reference set min distance
        """
        ref = np.asarray(self.reference_points, dtype=float)
        if ref.ndim == 1:
            ref = ref.reshape(1, -1)
        if ref.ndim != 2:
            raise ValueError("reference_points must be a vector or matrix")
        if ref.shape[1] != cloud.x.shape[1]:
            raise ValueError(
                f"Reference points have dimension {ref.shape[1]}, "
                f"but cloud has dimension {cloud.x.shape[1]}"
            )
        n_brs = NearestNeighbors(n_neighbors=1).fit(ref)
        distances, _ = n_brs.kneighbors(cloud.x)
        return distances[:, 0]
