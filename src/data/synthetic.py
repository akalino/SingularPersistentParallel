"""
Synthetic point-cloud generators for scaling and topology experiments.

The functions here are intentionally lightweight. They return numpy arrays of
shape (n_pts, emb_dim), and optionally labels for clustered examples.

Conventions:
    - n_pts: number of points
    - emb_dim: ambient embedding dimension
    - rng: np.random.Generator

Many of these are brought over from EmbeddingCollapseSafety - geometry as they
relate to LLMs with additional standard topological spaces added in for the
purpose of this work existing independently from that pipeline.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np


def _pad_to_dim(x: np.ndarray, emb_dim: int) -> np.ndarray:
    """
    Pad a lower-dimensional cloud with zeros to emb_dim.
    """
    if x.shape[1] > emb_dim:
        raise ValueError(
            f"Cannot pad cloud of dimension {x.shape[1]} down to emb_dim={emb_dim}."
        )

    if x.shape[1] == emb_dim:
        return x

    pad = np.zeros((x.shape[0], emb_dim - x.shape[1]), dtype=float)
    return np.hstack([x, pad])


def _random_rotate(x: np.ndarray, emb_dim: int, rng: np.random.Generator) -> np.ndarray:
    """
    Embed x in R^emb_dim and apply a random orthogonal rotation.

    This prevents all structured examples from being axis-aligned.
    """
    x = _pad_to_dim(x, emb_dim)

    q, _ = np.linalg.qr(rng.normal(size=(emb_dim, emb_dim)))
    return x @ q.T


def gaussian(n_pts: int, emb_dim: int, rng: np.random.Generator) -> np.ndarray:
    """
    Standard isotropic Gaussian cloud.
    """
    return rng.normal(size=(n_pts, emb_dim))


def spiked_gaussian(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    spike: float = 5.0,
) -> np.ndarray:
    """
    Gaussian cloud with the first coordinate stretched.
    """
    x = rng.normal(size=(n_pts, emb_dim))
    x[:, 0] *= spike
    return x


def sphere(n_pts: int, emb_dim: int, rng: np.random.Generator) -> np.ndarray:
    """
    Points on the unit sphere S^{emb_dim - 1} in R^emb_dim.
    """
    x = rng.normal(size=(n_pts, emb_dim))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def cube(n_pts: int, emb_dim: int, rng: np.random.Generator) -> np.ndarray:
    """
    Uniform cloud in [-1, 1]^emb_dim.
    """
    return rng.uniform(low=-1.0, high=1.0, size=(n_pts, emb_dim))


def uniform_cube(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    low: float = -1.0,
    high: float = 1.0,
) -> np.ndarray:
    """
    Uniform cloud in [low, high]^emb_dim.

    This is a paper-friendly baseline for coordinate/range-based covers:
    points are spread relatively uniformly across all coordinate directions.
    """
    return rng.uniform(
        low=float(low),
        high=float(high),
        size=(n_pts, emb_dim),
    )


def uniform_box(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    low: float = -1.0,
    high: float = 1.0,
    stretch: float = 8.0,
    stretch_dim: int = 0,
) -> np.ndarray:
    """
    Uniform cloud in an anisotropic box.

    Starts with [low, high]^emb_dim, then stretches one coordinate. This is a
    useful stress case for coordinate interval covers because there is a clear
    long coordinate direction for slicing.

    Args:
        stretch:
            Multiplicative stretch applied to one coordinate.

        stretch_dim:
            Coordinate index to stretch.
    """
    if emb_dim <= 0:
        raise ValueError("emb_dim must be positive.")

    stretch_dim = int(stretch_dim)

    if stretch_dim < 0 or stretch_dim >= emb_dim:
        raise ValueError(
            f"stretch_dim must be in [0, {emb_dim - 1}], got {stretch_dim}."
        )

    x = rng.uniform(
        low=float(low),
        high=float(high),
        size=(n_pts, emb_dim),
    )

    x[:, stretch_dim] *= float(stretch)

    return x

def circle(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    noise: float = 0.0,
    random_rotate: bool = True,
) -> np.ndarray:
    """
    Noisy circle S^1 embedded in R^emb_dim.

    Expected topology at appropriate scales:
        beta_0 = 1
        beta_1 = 1
    """
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_pts)

    x = np.column_stack(
        [
            np.cos(theta),
            np.sin(theta),
        ]
    )

    if noise > 0:
        x = x + noise * rng.normal(size=x.shape)

    if random_rotate:
        return _random_rotate(x, emb_dim, rng)

    return _pad_to_dim(x, emb_dim)


def two_circles(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    separation: float = 3.0,
    noise: float = 0.0,
    random_rotate: bool = True,
    return_labels: bool = False,
):
    """
    Two disjoint noisy circles.

    Expected topology at appropriate scales:
        beta_0 = 2
        beta_1 = 2
    """
    n1 = n_pts // 2
    n2 = n_pts - n1

    x1 = circle(n1, 2, rng, noise=noise, random_rotate=False)
    x2 = circle(n2, 2, rng, noise=noise, random_rotate=False)

    x1[:, 0] -= separation / 2.0
    x2[:, 0] += separation / 2.0

    x = np.vstack([x1, x2])
    labels = np.concatenate(
        [
            np.zeros(n1, dtype=int),
            np.ones(n2, dtype=int),
        ]
    )

    perm = rng.permutation(n_pts)
    x = x[perm]
    labels = labels[perm]

    if random_rotate:
        x = _random_rotate(x, emb_dim, rng)
    else:
        x = _pad_to_dim(x, emb_dim)

    if return_labels:
        return x, labels

    return x


def figure_eight(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    noise: float = 0.0,
    random_rotate: bool = True,
) -> np.ndarray:
    """
    Figure-eight curve, modeled as two tangent circles.

    Expected topology at appropriate scales:
        beta_0 = 1
        beta_1 = 2
    """
    n1 = n_pts // 2
    n2 = n_pts - n1

    theta1 = rng.uniform(0.0, 2.0 * np.pi, size=n1)
    theta2 = rng.uniform(0.0, 2.0 * np.pi, size=n2)

    left = np.column_stack(
        [
            -1.0 + np.cos(theta1),
            np.sin(theta1),
        ]
    )
    right = np.column_stack(
        [
            1.0 + np.cos(theta2),
            np.sin(theta2),
        ]
    )

    x = np.vstack([left, right])

    if noise > 0:
        x = x + noise * rng.normal(size=x.shape)

    if random_rotate:
        return _random_rotate(x, emb_dim, rng)

    return _pad_to_dim(x, emb_dim)


def annulus(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    inner_radius: float = 0.75,
    outer_radius: float = 1.25,
    random_rotate: bool = True,
) -> np.ndarray:
    """
    Uniform points in a planar annulus.

    Expected topology at appropriate scales:
        beta_0 = 1
        beta_1 = 1
    """
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_pts)

    # Area-uniform radius.
    u = rng.uniform(inner_radius**2, outer_radius**2, size=n_pts)
    r = np.sqrt(u)

    x = np.column_stack(
        [
            r * np.cos(theta),
            r * np.sin(theta),
        ]
    )

    if random_rotate:
        return _random_rotate(x, emb_dim, rng)

    return _pad_to_dim(x, emb_dim)


def torus(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    major_radius: float = 2.0,
    minor_radius: float = 0.75,
    noise: float = 0.0,
    random_rotate: bool = True,
) -> np.ndarray:
    """
    Torus embedded first in R^3, then padded/rotated into R^emb_dim.

    Expected topology at appropriate scales:
        beta_0 = 1
        beta_1 = 2
        beta_2 = 1
    """
    if emb_dim < 3:
        raise ValueError("torus requires emb_dim >= 3.")

    u = rng.uniform(0.0, 2.0 * np.pi, size=n_pts)
    v = rng.uniform(0.0, 2.0 * np.pi, size=n_pts)

    x = np.column_stack(
        [
            (major_radius + minor_radius * np.cos(v)) * np.cos(u),
            (major_radius + minor_radius * np.cos(v)) * np.sin(u),
            minor_radius * np.sin(v),
        ]
    )

    if noise > 0:
        x = x + noise * rng.normal(size=x.shape)

    if random_rotate:
        return _random_rotate(x, emb_dim, rng)

    return _pad_to_dim(x, emb_dim)


def swiss_roll(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    noise: float = 0.0,
    random_rotate: bool = True,
) -> np.ndarray:
    """
    Swiss roll surface in R^3, padded/rotated into R^emb_dim.

    Usually used as a nonlinear manifold benchmark rather than a clean homology
    target.
    """
    if emb_dim < 3:
        raise ValueError("swiss_roll requires emb_dim >= 3.")

    t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(size=n_pts))
    h = rng.uniform(-1.0, 1.0, size=n_pts)

    x = np.column_stack(
        [
            t * np.cos(t),
            h,
            t * np.sin(t),
        ]
    )

    x = x / np.std(x, axis=0, keepdims=True)

    if noise > 0:
        x = x + noise * rng.normal(size=x.shape)

    if random_rotate:
        return _random_rotate(x, emb_dim, rng)

    return _pad_to_dim(x, emb_dim)


def clustered_gaussian(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    n_clusters: int = 8,
    cluster_std: float = 0.5,
    center_scale: float = 4.0,
    shuffle: bool = True,
    return_labels: bool = False,
):
    """
    Simple clustered Gaussian point cloud.
    """
    counts = np.full(n_clusters, n_pts // n_clusters, dtype=int)
    counts[: n_pts % n_clusters] += 1

    centers = rng.normal(scale=center_scale, size=(n_clusters, emb_dim))

    xs = []
    labels = []

    for k, nk in enumerate(counts):
        xs.append(centers[k] + cluster_std * rng.normal(size=(nk, emb_dim)))
        labels.append(np.full(nk, k, dtype=int))

    x = np.vstack(xs)
    y = np.concatenate(labels)

    if shuffle:
        perm = rng.permutation(n_pts)
        x = x[perm]
        y = y[perm]

    if return_labels:
        return x, y

    return x


def anisotropic_mixture_gaussian(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    n_clusters: int = 4,
    cluster_std: float = 0.5,
    center_scale: float = 4.0,
    anisotropy: float = 5.0,
    shuffle: bool = True,
    return_labels: bool = False,
):
    """
    Mixture of anisotropic Gaussians with random orientations.
    """
    counts = np.full(n_clusters, n_pts // n_clusters, dtype=int)
    counts[: n_pts % n_clusters] += 1

    centers = rng.normal(
        loc=0.0,
        scale=center_scale,
        size=(n_clusters, emb_dim),
    )

    xs = []
    labels = []

    for k, nk in enumerate(counts):
        q, _ = np.linalg.qr(rng.normal(size=(emb_dim, emb_dim)))

        scales = np.linspace(anisotropy, 1.0, emb_dim)
        scales = cluster_std * scales

        z = rng.normal(size=(nk, emb_dim)) * scales
        pts = centers[k] + z @ q.T

        xs.append(pts)
        labels.append(np.full(nk, k, dtype=int))

    x = np.vstack(xs)
    y = np.concatenate(labels)

    if shuffle:
        perm = rng.permutation(n_pts)
        x = x[perm]
        y = y[perm]

    if return_labels:
        return x, y

    return x


def low_rank_plus_noise(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    rank: int = 8,
    signal_scale: float = 1.0,
    noise_scale: float = 0.1,
) -> np.ndarray:
    """
    Low-rank signal plus isotropic noise.
    """
    rank = min(int(rank), emb_dim)

    z = rng.normal(size=(n_pts, rank))
    basis, _ = np.linalg.qr(rng.normal(size=(emb_dim, rank)))

    signal = signal_scale * (z @ basis.T)
    noise = noise_scale * rng.normal(size=(n_pts, emb_dim))

    return signal + noise


def heavy_tailed(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    deg_free: float = 3.0,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Heavy-tailed point cloud using a Student-t distribution.
    """
    return scale * rng.standard_t(df=deg_free, size=(n_pts, emb_dim))


def clustered_sphere(
    n_pts: int,
    emb_dim: int,
    rng: np.random.Generator,
    n_clusters: int = 4,
    cluster_std: float = 0.15,
    shuffle: bool = True,
    return_labels: bool = False,
):
    """
    Clustered points on the unit sphere.
    """
    counts = np.full(n_clusters, n_pts // n_clusters, dtype=int)
    counts[: n_pts % n_clusters] += 1

    centers = rng.normal(size=(n_clusters, emb_dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8

    xs = []
    labels = []

    for k, nk in enumerate(counts):
        pts = centers[k] + cluster_std * rng.normal(size=(nk, emb_dim))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True) + 1e-8

        xs.append(pts)
        labels.append(np.full(nk, k, dtype=int))

    x = np.vstack(xs)
    y = np.concatenate(labels)

    if shuffle:
        perm = rng.permutation(n_pts)
        x = x[perm]
        y = y[perm]

    if return_labels:
        return x, y

    return x


GENERATORS: Dict[str, Callable] = {
    "gaussian": gaussian,
    "spiked_gaussian": spiked_gaussian,
    "sphere": sphere,
    "cube": cube,
    "uniform_cube": uniform_cube,
    "uniform_box": uniform_box,
    "circle": circle,
    "two_circles": two_circles,
    "figure_eight": figure_eight,
    "annulus": annulus,
    "torus": torus,
    "swiss_roll": swiss_roll,
    "clustered_gaussian": clustered_gaussian,
    "anisotropic_mixture_gaussian": anisotropic_mixture_gaussian,
    "low_rank_plus_noise": low_rank_plus_noise,
    "heavy_tailed": heavy_tailed,
    "clustered_sphere": clustered_sphere,
}

def make_cloud(
    name: str,
    n_pts: int,
    emb_dim: int,
    seed: int = 0,
    **kwargs,
) -> np.ndarray:
    """
    Generate a synthetic cloud by name.
    """
    if name not in GENERATORS:
        options = ", ".join(sorted(GENERATORS))
        raise ValueError(f"Unknown generator {name!r}. Available generators: {options}")

    rng = np.random.default_rng(seed)
    return GENERATORS[name](n_pts=n_pts, emb_dim=emb_dim, rng=rng, **kwargs)
