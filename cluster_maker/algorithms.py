###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

from collections import deque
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


def _dbscan_from_distances(
    distances: np.ndarray,
    eps: float,
    min_samples: int,
) -> np.ndarray:
    """Run DBSCAN expansion using a precomputed distance matrix."""
    neighbours = [np.flatnonzero(row <= eps) for row in distances]
    core_points = np.fromiter(
        (len(points) >= min_samples for points in neighbours),
        dtype=bool,
        count=len(neighbours),
    )
    # -2 means not visited yet; -1 is reserved for noise.
    labels = np.full(len(distances), -2, dtype=int)
    cluster_id = 0

    for point_id in range(len(distances)):
        if labels[point_id] != -2:
            continue
        if not core_points[point_id]:
            labels[point_id] = -1
            continue

        labels[point_id] = cluster_id
        queue = deque()
        queued = np.zeros(len(distances), dtype=bool)
        for neighbour_id in neighbours[point_id]:
            neighbour_id = int(neighbour_id)
            if not queued[neighbour_id]:
                queue.append(neighbour_id)
                queued[neighbour_id] = True

        while queue:
            candidate = queue.popleft()
            if labels[candidate] == -1:
                # A point first seen as noise can still be a border point.
                labels[candidate] = cluster_id
            if labels[candidate] != -2:
                continue

            labels[candidate] = cluster_id
            if core_points[candidate]:
                for neighbour_id in neighbours[candidate]:
                    neighbour_id = int(neighbour_id)
                    if labels[neighbour_id] in (-2, -1) and not queued[neighbour_id]:
                        queue.append(neighbour_id)
                        queued[neighbour_id] = True

        cluster_id += 1

    return labels


def pattern_clustering(
    X: np.ndarray,
    eps: Optional[float] = None,
    min_samples: int = 5,
) -> np.ndarray:
    """Cluster dense, arbitrarily shaped groups in two-dimensional data.

    This density-based method can separate rings, arcs, and other regular
    patterns that centroid-based K-means may split incorrectly. It does not
    require the number of clusters in advance. Points that do not belong to a
    dense group receive label ``-1`` (noise).

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
        Finite two-dimensional observations.
    eps : float or None, default None
        Maximum distance for neighbouring points. When None, a value is
        selected from a search over k-neighbour distances, favouring stable,
        balanced groups with little noise. Set this explicitly for data with
        strongly different point densities.
    min_samples : int, default 5
        Number of points in an epsilon-neighbourhood (including the point
        itself) required to form a dense region.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster IDs from zero upwards; noise points are labelled -1.

    Raises
    ------
    TypeError
        If X is not a NumPy array or min_samples is not an integer.
    ValueError
        If the data or parameters have invalid dimensions or values.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("X must have shape (n_samples, 2).")
    if not np.issubdtype(X.dtype, np.number):
        raise TypeError("X must contain numeric values.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values.")
    if isinstance(min_samples, bool) or not isinstance(min_samples, (int, np.integer)):
        raise TypeError("min_samples must be an integer.")
    if min_samples < 1:
        raise ValueError("min_samples must be positive.")
    if len(X) < min_samples:
        raise ValueError("X must contain at least min_samples observations.")
    if eps is not None and (not np.isfinite(eps) or eps <= 0):
        raise ValueError("eps must be a positive finite number or None.")

    values = X.astype(float, copy=False)
    differences = values[:, np.newaxis, :] - values[np.newaxis, :, :]
    distances = np.sqrt(np.sum(differences * differences, axis=2))

    if eps is not None:
        return _dbscan_from_distances(distances, float(eps), int(min_samples))

    # Use each point's min_samples-th neighbour distance to set a data-scale
    # range. Candidate radii are tested for a stable plateau in cluster count.
    neighbour_rank = int(min_samples) - 1
    k_distances = np.partition(distances, neighbour_rank, axis=1)[:, neighbour_rank]
    quantiles = np.linspace(0.60, 0.99, 40)
    candidate_eps = np.unique(np.quantile(k_distances, quantiles))
    candidate_labels = [
        _dbscan_from_distances(distances, float(radius), int(min_samples))
        for radius in candidate_eps
    ]

    summaries = []
    for labels in candidate_labels:
        cluster_ids = np.unique(labels[labels >= 0])
        sizes = np.asarray([(labels == cluster_id).sum() for cluster_id in cluster_ids])
        noise_fraction = float(np.mean(labels < 0))
        size_cv = float(sizes.std() / sizes.mean()) if len(sizes) else float("inf")
        summaries.append((len(cluster_ids), noise_fraction, size_cv))

    # Prefer the first radius where at least two reasonably balanced clusters
    # persist through the next two radius candidates with little noise.
    for index, (n_clusters, noise_fraction, size_cv) in enumerate(summaries):
        if n_clusters < 2 or noise_fraction > 0.10 or size_cv > 0.20:
            continue
        if all(summaries[next_index][0] == n_clusters
               for next_index in range(index + 1, min(index + 3, len(summaries)))):
            if index + 2 < len(summaries):
                return candidate_labels[index]

    # Fallback for patterns that are less evenly sized: keep multiple clusters
    # if possible, and trade off noise against unequal cluster sizes.
    eligible = [
        index for index, (n_clusters, _, _) in enumerate(summaries)
        if n_clusters >= 2
    ]
    if not eligible:
        return candidate_labels[-1]
    best_index = min(
        eligible,
        key=lambda index: summaries[index][1] + 0.35 * min(summaries[index][2], 2.0),
    )
    return candidate_labels[best_index]
