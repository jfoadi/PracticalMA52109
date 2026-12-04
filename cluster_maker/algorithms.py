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


def density_based_clustering(
    X: np.ndarray,
    eps: Optional[float] = None,
    min_samples: int = 5,
) -> np.ndarray:
    """Group points that can reach one another through nearby neighbours.

    Unlike K-means, this can follow curved or unevenly shaped groups instead
    of splitting everything into round regions around centres. Points that do
    not connect to a group receive label ``-1``.

    If ``eps`` is omitted, the function uses the 90th percentile of distances
    to each point's ``min_samples``-th neighbour, with a small margin. This
    adapts the radius to the data's typical spacing. Set ``eps`` directly when
    you want to choose how close points must be.
    """
    if (not isinstance(X, np.ndarray) or X.ndim != 2 or X.shape[1] != 2
            or X.shape[0] == 0 or not np.issubdtype(X.dtype, np.number)
            or np.iscomplexobj(X) or not np.isfinite(X).all()):
        raise ValueError("X must be a non-empty 2D array of finite real numbers.")
    if not isinstance(min_samples, (int, np.integer)) or not 1 <= min_samples <= len(X):
        raise ValueError("min_samples must be a whole number from 1 to the number of points.")
    if eps is not None and (
        not isinstance(eps, (int, float, np.integer, np.floating))
        or not np.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("eps must be a positive number or None.")

    # Checks how far apart every pair of points is, then reuse those distances.
    differences = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    distances = np.sqrt(np.sum(differences ** 2, axis=2))

    if eps is None:
        # Estimate a useful radius from the distances to nearby points.
        neighbour_distances = np.partition(
            distances, min_samples - 1, axis=1
        )[:, min_samples - 1]
        eps = float(np.quantile(neighbour_distances, 0.9) * 1.25)
        if eps <= 0:
            eps = float(np.finfo(float).eps)

    # Saves each point's nearby neighbours so cluster growth is easy to follow.
    neighbours = [np.flatnonzero(row <= eps) for row in distances]
    # -2 means not checked yet; -1 is reserved for points outside any group.
    unvisited = -2
    labels = np.full(X.shape[0], unvisited, dtype=int)
    cluster_id = 0

    for point_id in range(X.shape[0]):
        if labels[point_id] != unvisited:
            continue

        nearby = neighbours[point_id]
        if len(nearby) < min_samples:
            labels[point_id] = -1
            continue

        labels[point_id] = cluster_id
        pending = deque(nearby) ##this deque is a new function not used in class
        queued = set(nearby)

        #  Essentially, each nearby point can add its own nearby points.
        while pending:
            neighbour_id = pending.popleft()
            if labels[neighbour_id] == -1:
                # A point that is first seen alone may be reached from a growing group.
                labels[neighbour_id] = cluster_id
            elif labels[neighbour_id] != unvisited:
                continue

            labels[neighbour_id] = cluster_id
            neighbour_nearby = neighbours[neighbour_id]
            if len(neighbour_nearby) >= min_samples:
                for candidate in neighbour_nearby:
                    if candidate not in queued:
                        pending.append(candidate)
                        queued.add(candidate)

        cluster_id += 1

    return labels
