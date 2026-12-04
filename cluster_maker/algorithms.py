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



## adding my new functions to effectively cluster two-dimensional data arranged in regular
## patterns of points like those contained in data files *difficult_data01.csv* and 
## *difficult_data02.csv*, available in the folder `data`:


def neighbour_clustering(
    X: np.ndarray,
    factor: float = 5.0,
    min_cluster_size: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster data by linking points that are close to each other.

    Two points are "neighbours" if their distance is smaller than
    factor * (typical distance between a point and its nearest neighbour).
    Points that can be reached from each other through a chain of
    neighbours belong to the same cluster. The number of clusters is
    found automatically, and clusters can have any shape.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    factor : float, default 5.0
        How many times the typical nearest-neighbour distance two points
        can be apart and still be linked.
    min_cluster_size : int, default 15
        Clusters smaller than this are treated as outliers and joined
        to the cluster of their nearest point.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if factor <= 0:
        raise ValueError("factor must be positive.")
    n_samples = X.shape[0]

    # Distances between all pairs of points (broadcasting, as in assign_clusters)
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=2) # (n_samples, n_samples)

    # Typical spacing: median distance from each point to its nearest neighbour
    np.fill_diagonal(distances, np.inf) # ignore distance to itself
    spacing = np.median(distances.min(axis=1))
    neighbours = distances < factor * spacing   # True where two points are linked

    # Give a label to each group of linked points (flood fill)
    labels = np.full(n_samples, -1, dtype=int)
    current = 0
    for start in range(n_samples):
        if labels[start] == -1: # point not labelled yet
            labels[start] = current
            to_visit = [start]
            while to_visit:
                point = to_visit.pop()
                new = np.flatnonzero(neighbours[point] & (labels == -1))
                labels[new] = current
                to_visit.extend(new.tolist())
            current += 1

    # Small groups are outliers: give them the label of their nearest big cluster
    sizes = np.bincount(labels)
    big = sizes[labels] >= min_cluster_size
    if np.any(big):
        for i in np.flatnonzero(~big):
            nearest = np.argmin(np.where(big, distances[i], np.inf))
            labels[i] = labels[nearest]
    # Renumber the labels as 0, 1, ..., k-1
    _, labels = np.unique(labels, return_inverse=True)

    k = int(labels.max()) + 1
    centroids = update_centroids(X, labels, k)
    return labels, centroids
