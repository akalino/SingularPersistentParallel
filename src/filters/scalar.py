"""
Helpers for projection filters
"""
import numpy as np

from sklearn.neighbors import NearestNeighbors


def largest_range_coordinate(_x):
    """

    :param _x: point cloud
    :return: filter for largest range
    """
    _x = np.asarray(_x)
    ranges = _x.max(axis=0) - _x.min(axis=0)
    j = int(np.argmax(ranges))
    return _x[:, j], {"filter_kind": "largest_range_coordinate", "coordinate": j}


def pca_first_component(_x):
    """
    :param _x: point cloud
    :return: filter for pca
    """
    _x = np.asarray(_x)
    xc = _x - _x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    direction = vt[0]
    values = xc @ direction
    return values, {"filter_kind": "pca", "coordinate": None}


def radial_distance_centroid(_x):
    """

    :param _x: point cloud
    :return: radial distance filter
    """
    _x = np.asarray(_x)
    c = _x.mean(axis=0)
    values = np.linalg.norm(_x - c, axis=1)
    return values, {"filter_kind": "radial_distance_centroid", "coordinate": None}


def farthest_landmark_distance(_x):
    """
    :param _x: point cloud
    :return: furthest landmark distance filter
    """
    _x = np.asarray(_x)
    c = _x.mean(axis=0)
    i = int(np.argmax(np.linalg.norm(_x - c, axis=1)))
    z = _x[i]
    values = np.linalg.norm(_x - z, axis=1)
    return values, {"filter_kind": "farthest_landmark_distance", "landmark_index": i}


def knn_eccentricity(_x, k=16):
    """
    :param _x: point cloud
    :param k: num nearest neighbors
    :return: eccentricity filter
    """
    _x = np.asarray(_x)
    n = len(_x)
    k_eff = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=k_eff).fit(_x)
    dists, _ = nn.kneighbors(_x)
    values = dists[:, 1:].mean(axis=1)
    return values, {"filter_kind": "knn_eccentricity", "k": k}


def scalar_filter_values(_x, kind, **kwargs):
    """
    wrapper for all filters

    :param _x: point cloud
    :param kind: string, filter type
    :param kwargs: addl args like nearest neighbors
    :return:
    """
    if kind == "largest_range_coordinate":
        return largest_range_coordinate(_x)

    if kind == "pca":
        return pca_first_component(_x)

    if kind == "radial_distance_centroid":
        return radial_distance_centroid(_x)

    if kind == "farthest_landmark_distance":
        return farthest_landmark_distance(_x)

    if kind == "knn_eccentricity":
        k = int(kwargs.get("k", 16))
        return knn_eccentricity(_x, k=k)

    raise ValueError(f"Unknown scalar filter kind: {kind}")
