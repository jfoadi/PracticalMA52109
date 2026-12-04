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


# ---------------------------------------------------------------------------
# Density-based clustering for regular patterns of compact groups
# ---------------------------------------------------------------------------

def _pairwise_distances(X: np.ndarray) -> np.ndarray:
    """
    Work out the straight-line distance between every pair of points.

    Returns
    -------
    distances : ndarray of shape (n_samples, n_samples)
        distances[i, j] is the distance between points i and j.
        The diagonal is set to infinity so a point never counts as its own neighbour.
    """
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances


def _connected_components(adjacency: np.ndarray) -> np.ndarray:
    """
    Find the groups of points that are linked together.

    adjacency[i, j] is True when points i and j are close enough to be linked.
    Two points get the same label if you can get from one to the other through
    a chain of linked points.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Component labels 0, 1, 2, ...
    """
    n_samples = adjacency.shape[0]
    labels = np.full(n_samples, -1, dtype=int)
    current = 0
    for start in range(n_samples):
        if labels[start] >= 0:
            continue
        labels[start] = current
        stack = [start]
        while stack:
            i = stack.pop()
            new = np.flatnonzero(adjacency[i] & (labels < 0))
            labels[new] = current
            stack.extend(new.tolist())
        current += 1
    return labels


def density_clustering(
    X: np.ndarray,
    n_neighbours: int = 5,
    eps_scale: float = 1.5,
    min_cluster_size: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster separate groups of points without having to choose k first.

    This is meant for data made of lots of separate groups, which may be
    stretched out, like the regular grids of blobs in the difficult_data files.
    K-means often merges or splits groups like these.

    How it works:
    1. For each point, find how far away its n_neighbours-th nearest neighbour
       is. The median of these distances tells us how tightly packed the
       points inside a group usually are.
    2. Set a linking distance, eps, a bit bigger than that (eps_scale times it).
    3. Points in dense areas ("core" points) that are closer than eps get
       linked, and each chain of linked core points becomes one cluster. Only
       core points are linked, so a few stray points sitting between two
       groups can't join them together.
    4. Every other point, plus any tiny group with fewer than min_cluster_size
       points, is added to the cluster of its nearest core point.

    Since eps comes from the data itself, the method adjusts to the scale of
    the data and works out the number of clusters by itself.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    n_neighbours : int, default 5
        Neighbour used to measure local density.
    eps_scale : float, default 1.5
        How far beyond the typical neighbour distance points are still linked.
        Bigger values merge groups more easily, and smaller values split them.
    min_cluster_size : int or None, default None
        Groups smaller than this are treated as stray points and merged into
        the nearest cluster. Defaults to max(n_neighbours, 1% of the samples).

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (n_clusters, n_features)
        Mean of each cluster, in the same format as kmeans.

    Notes
    -----
    All pairwise distances are stored, so memory grows with n_samples**2.
    This is fine for a few thousand points.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains missing or infinite values.")
    n_samples = X.shape[0]
    if not isinstance(n_neighbours, (int, np.integer)) or n_neighbours < 1:
        raise ValueError("n_neighbours must be a positive integer.")
    if n_samples <= n_neighbours:
        raise ValueError(
            f"Need more than n_neighbours ({n_neighbours}) samples, got {n_samples}."
        )
    if eps_scale <= 0:
        raise ValueError("eps_scale must be positive.")
    if min_cluster_size is None:
        min_cluster_size = max(n_neighbours, int(0.01 * n_samples))

    distances = _pairwise_distances(X)
    neighbour_dist = np.sort(distances, axis=1)[:, n_neighbours - 1]
    eps = eps_scale * np.median(neighbour_dist)

    # Link core points that are close to each other
    core = np.flatnonzero(neighbour_dist <= eps)
    labels = np.full(n_samples, -1, dtype=int)
    labels[core] = _connected_components(distances[np.ix_(core, core)] <= eps)

    # Attach non-core points to the cluster of their nearest core point
    others = np.flatnonzero(labels < 0)
    if others.size:
        nearest = core[np.argmin(distances[np.ix_(others, core)], axis=1)]
        labels[others] = labels[nearest]

    # Merge tiny groups (e.g. a few outliers) into the nearest larger cluster
    sizes = np.bincount(labels)
    small = np.isin(labels, np.flatnonzero(sizes < min_cluster_size))
    if small.any() and (~small).any():
        large_idx = np.flatnonzero(~small)
        small_idx = np.flatnonzero(small)
        nearest = large_idx[np.argmin(distances[np.ix_(small_idx, large_idx)], axis=1)]
        labels[small_idx] = labels[nearest]

    # Relabel clusters as 0, 1, 2, ... and compute their centroids
    _, labels = np.unique(labels, return_inverse=True)
    n_clusters = labels.max() + 1
    centroids = np.array([X[labels == c].mean(axis=0) for c in range(n_clusters)])
    return labels, centroids
