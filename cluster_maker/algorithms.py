###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

from typing import Tuple, Optional

import numpy as np
from sklearn.cluster import KMeans

from collections import deque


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
# Connectivity-based clustering for regular patterns of compact groups
# ---------------------------------------------------------------------------

def pairwise_distances(X: np.ndarray) -> np.ndarray:
    """
    Compute the matrix of Euclidean distances between all pairs of samples.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)

    Returns
    -------
    distances : ndarray of shape (n_samples, n_samples)
        distances[i, j] is the distance between samples i and j.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise TypeError("X must be a 2D NumPy array of shape (n_samples, n_features).")
    sq_norms = np.sum(X ** 2, axis=1)
    sq_dist = sq_norms[:, np.newaxis] + sq_norms[np.newaxis, :] - 2.0 * X @ X.T
    return np.sqrt(np.maximum(sq_dist, 0.0))   # clip tiny negative rounding errors


def connected_components(adjacency: np.ndarray) -> np.ndarray:
    """
    Label the connected components of a graph given by a boolean adjacency matrix.

    Two samples are in the same component if they can be joined by a chain of
    neighbouring samples (breadth-first search).

    Parameters
    ----------
    adjacency : ndarray of shape (n_samples, n_samples), dtype bool
        adjacency[i, j] is True if samples i and j are neighbours.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Component label of each sample, numbered 0, 1, 2, ... in order of discovery.
    """
    n_samples = adjacency.shape[0]
    labels = np.full(n_samples, -1, dtype=int)
    current = 0
    for start in range(n_samples):
        if labels[start] >= 0:
            continue
        labels[start] = current
        queue = deque([start])
        while queue:
            i = queue.popleft()
            new = np.flatnonzero(adjacency[i] & (labels < 0))
            labels[new] = current
            queue.extend(new.tolist())
        current += 1
    return labels


def _components_at(
    distances: np.ndarray, eps: float, min_cluster_size: int
) -> Tuple[np.ndarray, int]:
    """
    Connected components at linking distance eps, with small components
    (fewer than min_cluster_size samples) marked as noise (-1).

    Returns the labels (large components renumbered 0..k-1) and k.
    """
    raw = connected_components(distances <= eps)
    sizes = np.bincount(raw)
    large = np.flatnonzero(sizes >= min_cluster_size)
    mapping = np.full(sizes.shape[0], -1, dtype=int)
    mapping[large] = np.arange(large.shape[0])
    return mapping[raw], int(large.shape[0])


def connectivity_clustering(
    X: np.ndarray,
    n_clusters: Optional[int] = None,
    n_neighbours: int = 5,
    min_cluster_size: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster data arranged in patterns of separated, compact groups, such as
    regular grids of blobs, without relying on a random initialisation.

    Points are linked when they are closer than a distance eps; clusters are
    the connected groups of linked points. eps is chosen automatically from
    the data, so the method does not depend on the scale of the data:

    1. The typical local spacing s is the median distance from each point to
       its n_neighbours-th nearest neighbour.
    2. eps = factor * s is tried for a range of factors. For each, groups with
       fewer than min_cluster_size points are treated as noise.
    3. If n_clusters is given, the factor range giving that number of groups is
       used; otherwise the number of groups that stays the same over the widest
       range of factors (the most stable answer) is chosen. The middle of that
       range is used as eps.
    4. Noise points are assigned to the cluster of their nearest clustered point.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    n_clusters : int or None, default None
        Expected number of clusters. If None, it is found automatically.
    n_neighbours : int, default 5
        Neighbour used to measure the typical local spacing between points.
    min_cluster_size : int or None, default None
        Smallest group counted as a cluster. If None, max(5, 1% of n_samples).

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
        Mean of the points in each cluster (returned for consistency with kmeans).

    Raises
    ------
    TypeError
        If X is not a 2D NumPy array.
    ValueError
        If there are too few samples, invalid parameters, or no linking
        distance gives the requested number of clusters.

    Notes
    -----
    Memory and time grow with n_samples squared (all pairwise distances are
    stored), which is fine for datasets of a few thousand points.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise TypeError("X must be a 2D NumPy array of shape (n_samples, n_features).")
    n_samples = X.shape[0]
    if n_neighbours < 1 or n_neighbours >= n_samples:
        raise ValueError("n_neighbours must be at least 1 and smaller than the number of samples.")
    if n_clusters is not None and (n_clusters < 1 or n_clusters > n_samples):
        raise ValueError("n_clusters must be between 1 and the number of samples.")
    if min_cluster_size is None:
        min_cluster_size = max(5, int(0.01 * n_samples))
    if min_cluster_size < 1:
        raise ValueError("min_cluster_size must be a positive integer.")

    distances = pairwise_distances(X)
    neighbour_dist = np.sort(distances, axis=1)[:, n_neighbours]   # column 0 is the point itself
    spacing = float(np.median(neighbour_dist))
    if spacing == 0.0:
        raise ValueError("Too many identical points to estimate the spacing between points.")

    factors = np.geomspace(1.5, 30.0, 40)
    counts = np.array([_components_at(distances, f * spacing, min_cluster_size)[1]
                       for f in factors])

    if n_clusters is not None:
        candidates = np.flatnonzero(counts == n_clusters)
        if candidates.size == 0:
            raise ValueError(
                f"No linking distance gives {n_clusters} clusters "
                f"(found counts {sorted(set(counts.tolist()))}). Try n_clusters=None."
            )
        # longest consecutive run of the requested count
        runs = np.split(candidates, np.flatnonzero(np.diff(candidates) != 1) + 1)
        best_run = max(runs, key=len)
    else:
        # most stable count (ignoring "everything is one cluster")
        best_run, best_len = None, 0
        start = 0
        for i in range(1, len(counts) + 1):
            if i == len(counts) or counts[i] != counts[start]:
                if counts[start] >= 2 and i - start > best_len:
                    best_run, best_len = np.arange(start, i), i - start
                start = i
        if best_run is None:
            best_run = np.arange(len(counts))[-1:]   # data form a single group

    eps = factors[best_run[len(best_run) // 2]] * spacing
    labels, k = _components_at(distances, eps, min_cluster_size)

    noise = labels < 0
    if np.any(noise) and k > 0:
        clustered = np.flatnonzero(~noise)
        nearest = clustered[np.argmin(distances[np.ix_(noise, clustered)], axis=1)]
        labels[noise] = labels[nearest]

    centroids = np.array([X[labels == c].mean(axis=0) for c in range(k)])
    return labels, centroids