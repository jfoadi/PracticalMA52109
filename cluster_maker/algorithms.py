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


## Task 5 - Performing single-linkage clustering
## Idea - It connects the neighbouring points and then remove the longest connection
## that separates different groups, thus, ensuring robust clustering for the difficult datasets.
def single_linkage(
    X: np.ndarray,
    k: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform single-linkage clustering using a minimum spanning tree.

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
        Two-dimensional dataset.
    k : int or None, default None
        Number of clusters. If None, estimate it from the
        gaps between connection distances.

    Returns
    -------
    labels : ndarray
        Cluster label assigned to each data point.
    centroids : ndarray
        Mean coordinates of the identified clusters.
    """
    # Validate the input data
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("X must contain exactly two features.")

    if len(X) < 2:
        raise ValueError("At least two data points are required.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must not contain missing or infinite values.")

    n_samples = X.shape[0]

    # Validate the number of clusters if provided
    if k is not None:
        if not isinstance(k, (int, np.integer)):
            raise TypeError("k must be an integer.")

        if not 1 <= k <= n_samples:
            raise ValueError("k must be between 1 and the number of samples.")

    # Initialise arrays for storing connections between points
    visited = np.zeros(n_samples, dtype=bool)
    distances = np.full(n_samples, np.inf)
    parents = np.full(n_samples, -1, dtype=int)

    distances[0] = 0
    edges = []

    # Construct the minimum spanning tree
    for _ in range(n_samples):
        # Select the closest unvisited point
        i = np.argmin(np.where(visited, np.inf, distances))
        visited[i] = True

        # Store the connection to its neighbouring point
        if parents[i] != -1:
            edges.append((distances[i], parents[i], i))

        # Calculate Euclidean distances to all other points
        new_distances = np.linalg.norm(X - X[i], axis=1)

        # Update connections when a shorter distance is found
        mask = (~visited) & (new_distances < distances)
        distances[mask] = new_distances[mask]
        parents[mask] = i

    # Sort connections from shortest to longest
    edges.sort()
    weights = np.array([edge[0] for edge in edges])

    # Automatically estimate the number of clusters
    if k is None:
        k = 1
        positive_weights = weights[weights > 0]

        # Examine the longest connections for significant gaps
        longest = positive_weights[
            -max(10, len(positive_weights) // 10):
        ]

        if len(longest) > 1:
            ratios = longest[1:] / longest[:-1]
            gap = np.argmax(ratios)

            # A large increase suggests separation between groups
            if ratios[gap] >= 1.5:
                threshold = longest[gap + 1]
                k = 1 + np.count_nonzero(weights >= threshold)

    # Initially assign each point its own cluster
    labels = np.arange(n_samples)

    # Merge connected points, excluding the k-1 longest connections
    for _, i, j in edges[:n_samples - k]:
        labels[labels == labels[j]] = labels[i]

    # Assign cluster labels starting from zero
    _, labels = np.unique(labels, return_inverse=True)

    # Calculate the mean coordinates of each cluster
    centroids = np.array([
        X[labels == i].mean(axis=0)
        for i in range(k)
    ])

    return labels, centroids