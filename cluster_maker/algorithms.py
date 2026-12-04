###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

from typing import Tuple, Optional

import numpy as np
from sklearn.cluster import KMeans


def init_centroids(
    X: np.ndarray,
    k: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Initialise centroids by randomly sampling points from X without replacement.
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    n_samples = X.shape[0]
    if k > n_samples:
        raise ValueError("k cannot be larger than the number of samples.")

    rng = np.random.RandomState(random_state)
    indices = rng.choice(n_samples, size=k, replace=False)
    return X[indices]


def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Assign each sample to the nearest centroid (Euclidean distance).
    """
    # X: (n_samples, n_features)
    # centroids: (k, n_features)
    # Broadcast to compute distances
    diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=2)  # (n_samples, k)
    labels = np.argmin(distances, axis=1)
    return labels


def update_centroids(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Update centroids by taking the mean of points in each cluster.
    If a cluster becomes empty, re-initialise its centroid randomly from X.
    """
    n_features = X.shape[1]
    new_centroids = np.zeros((k, n_features), dtype=float)
    rng = np.random.RandomState(random_state)

    for cluster_id in range(k):
        mask = labels == cluster_id
        if not np.any(mask):
            # Empty cluster: re-initialise randomly
            idx = rng.randint(0, X.shape[0])
            new_centroids[cluster_id] = X[idx]
        else:
            new_centroids[cluster_id] = X[mask].mean(axis=0)

    return new_centroids


def kmeans(
    X: np.ndarray,
    k: int,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple manual K-means implementation.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k : int
        Number of clusters.
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 1e-4
        Convergence tolerance on centroid movement.
    random_state : int or None

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")

    centroids = init_centroids(X, k, random_state=random_state)
    for _ in range(max_iter):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, k, random_state=random_state)
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break

    labels = assign_clusters(X, centroids)
    return labels, centroids


def sklearn_kmeans(
    X: np.ndarray,
    k: int,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Thin wrapper around scikit-learn's KMeans.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")

    model = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=10,
    )
    model.fit(X)
    labels = model.labels_
    centroids = model.cluster_centers_
    return labels, centroids

def proximity_clustering(
    X: np.ndarray,
    scale: float = 6.0,
    min_cluster_fraction: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster data by linking nearby points into connected groups.

    Designed for data arranged in regular patterns of compact groups
    (e.g. grids of blobs), where the number of clusters is not known in
    advance. The number of clusters is found automatically.

    Algorithm
    ---------
    1. Compute all pairwise Euclidean distances.
    2. Estimate the typical spacing between neighbouring points as the
       median nearest-neighbour distance, and set a linking radius
       ``eps = scale * median_nn_distance``.
    3. Two points belong to the same cluster if they are connected by a
       chain of points, each within ``eps`` of the next (connected
       components, found with a depth-first search).
    4. Components smaller than ``min_cluster_fraction`` of the data are
       treated as outliers and assigned to the nearest large cluster
       using ``assign_clusters``.

    Because ``eps`` is derived from the data itself, the method adapts to
    the scale of any dataset and does not require k.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    scale : float, default 6.0
        Multiple of the median nearest-neighbour distance used as the
        linking radius. Larger values merge groups more easily.
    min_cluster_fraction : float, default 0.02
        Minimum size of a cluster, as a fraction of the number of samples.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster labels 0, 1, ..., k-1.
    centroids : ndarray of shape (k, n_features)
        Mean of the points in each cluster.

    Raises
    ------
    TypeError
        If X is not a NumPy array.
    ValueError
        If X is not 2D, has fewer than 2 samples, or parameters are invalid.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("X must be a 2D array with at least 2 samples.")
    if scale <= 0:
        raise ValueError("scale must be positive.")
    if not 0 <= min_cluster_fraction < 1:
        raise ValueError("min_cluster_fraction must be in [0, 1).")

    n_samples = X.shape[0]

    # 1-2. Pairwise distances and data-driven linking radius
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=2)  # (n_samples, n_samples)
    np.fill_diagonal(distances, np.inf)
    eps = scale * np.median(distances.min(axis=1))

    # 3. Connected components via depth-first search
    components = -np.ones(n_samples, dtype=int)
    n_components = 0
    for start in range(n_samples):
        if components[start] != -1:
            continue
        components[start] = n_components
        stack = [start]
        while stack:
            current = stack.pop()
            neighbours = np.where(
                (distances[current] <= eps) & (components == -1)
            )[0]
            components[neighbours] = n_components
            stack.extend(neighbours.tolist())
        n_components += 1

    # 4. Keep large components; reassign outliers to the nearest one
    sizes = np.bincount(components)
    min_size = max(1, int(min_cluster_fraction * n_samples))
    large = np.where(sizes >= min_size)[0]
    if len(large) == 0:
        large = np.array([np.argmax(sizes)])

    centroids = np.array([X[components == c].mean(axis=0) for c in large])
    labels = np.empty(n_samples, dtype=int)
    for new_id, comp_id in enumerate(large):
        labels[components == comp_id] = new_id

    outliers = ~np.isin(components, large)
    if np.any(outliers):
        labels[outliers] = assign_clusters(X[outliers], centroids)
        centroids = update_centroids(X, labels, len(large))

    return labels, centroids