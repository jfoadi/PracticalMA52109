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


def dbscan(X: np.ndarray, eps: float = 0.1, min_samples: int = 5) -> np.ndarray:
    """
    Cluster points by density using DBSCAN.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    eps : float, default 0.1
        Maximum distance between points in the same neighbourhood.
    min_samples : int, default 5
        Minimum number of points, including the point itself, needed to form
        a dense region.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster labels, with -1 indicating noise points.
    """

    # error handling for input parameters
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        raise TypeError("X must contain real numeric values.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values.")
    if isinstance(eps, (bool, np.bool_)) or not isinstance(eps, (int, float, np.integer, np.floating)):
        raise TypeError("eps must be a positive finite number.")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number.")
    if isinstance(min_samples, (bool, np.bool_)) or not isinstance(min_samples, (int, np.integer)):
        raise TypeError("min_samples must be a positive integer.")
    if min_samples < 1:
        raise ValueError("min_samples must be a positive integer.")

    # Compute pairwise distances
    points = X.astype(float, copy=False)
    differences = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    distances = np.sqrt(np.sum(differences * differences, axis=2))

    # Initialize labels: -2 for unvisited, -1 for noise, >=0 for cluster IDs
    unvisited = -2
    noise = -1
    labels = np.full(points.shape[0], unvisited, dtype=int)
    cluster_id = 0

    # Loop through each point and assign clusters based on density
    for point_index in range(points.shape[0]):
        if labels[point_index] != unvisited:
            continue

        # Find neighbors within distance of input parameter eps
        neighbors = np.flatnonzero(distances[point_index] <= eps)
        if neighbors.size < min_samples:
            labels[point_index] = noise
            continue

        # Start a new cluster
        labels[point_index] = cluster_id
        seeds = neighbors.tolist()
        queued = np.zeros(points.shape[0], dtype=bool)
        queued[neighbors] = True
        cursor = 0

        # Expand the cluster by checking each seed point's neighbors
        while cursor < len(seeds):
            candidate = seeds[cursor]
            cursor += 1

            # If the candidate point is noise, assign it to the current cluster
            if labels[candidate] == noise:
                labels[candidate] = cluster_id
            if labels[candidate] != unvisited:
                continue

            # Assign the candidate point to the current cluster and find its neighbors
            labels[candidate] = cluster_id
            candidate_neighbors = np.flatnonzero(distances[candidate] <= eps)
            if candidate_neighbors.size >= min_samples:
                for neighbor in candidate_neighbors:
                    if not queued[neighbor]:
                        seeds.append(int(neighbor))
                        queued[neighbor] = True

        # Increment the cluster ID for the next cluster
        cluster_id += 1

    return labels


def sklearn_kmeans(X: np.ndarray, k: int, random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Thin wrapper around scikit-learn's KMeans.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
    """

    # error handling for input parameters
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")

    # Initialize and fit the KMeans model
    model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    model.fit(X)

    # Get labels and centroids from the fitted model
    labels = model.labels_
    centroids = model.cluster_centers_
    return labels, centroids