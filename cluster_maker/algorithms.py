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


## QUESTION 5 ##

from collections import deque
from typing import Optional, Tuple
import numpy as np

from cluster_maker.preprocessing import standardise_features


def estimate_epsilon(
    X: np.ndarray,
    min_samples: int = 4,
    percentile: float = 90.0,
) -> float:
    """
    Estimate a scale-aware neighbourhood radius (`eps`) from `min_samples`-nearest
    neighbour distances so the algorithm adapts to point density and spacing across
    different regular 2D patterns without hardcoding a magic number.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[0] < 2:
        raise ValueError("X must be a 2D array with at least 2 samples.")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1.")
    if not (0.0 < percentile <= 100.0):
        raise ValueError("percentile must be in (0, 100].")

    n_samples = X_arr.shape[0]
    # Pairwise Euclidean distance matrix of shape (n_samples, n_samples)
    diff = X_arr[:, np.newaxis, :] - X_arr[np.newaxis, :, :]
    dist_matrix = np.linalg.norm(diff, axis=2)

    # Sort distances from each point to all other points (index 0 is self-distance 0.0)
    sorted_dists = np.sort(dist_matrix, axis=1)
    k_idx = min(min_samples, n_samples - 1)
    k_dists = sorted_dists[:, k_idx]

    # Filter out exact zero distances where possible so dense duplicates don't collapse eps
    positive_dists = k_dists[k_dists > 0.0]
    target_dists = positive_dists if positive_dists.size > 0 else k_dists
    eps = float(np.percentile(target_dists, percentile))

    if eps <= 0.0:
        # Fallback to median pairwise non-zero distance if points are very tight
        non_zero = dist_matrix[dist_matrix > 0.0]
        eps = float(np.median(non_zero)) if non_zero.size > 0 else 1.0

    return max(eps, 1e-8)


def _compute_cluster_centroids(
    X: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """
    Compute mean coordinates for each cluster ID in `0 .. n_clusters - 1`.
    If a cluster has no points, fall back to the overall feature mean so shape
    `(n_clusters, n_features)` is always preserved.
    """
    n_features = X.shape[1]
    centroids = np.zeros((n_clusters, n_features), dtype=float)
    overall_mean = np.mean(X, axis=0)

    for c in range(n_clusters):
        mask = labels == c
        if np.any(mask):
            centroids[c] = np.mean(X[mask], axis=0)
        else:
            centroids[c] = overall_mean

    return centroids


def neighbourhood_cluster(
    X: np.ndarray,
    eps: Optional[float] = None,
    min_samples: int = 4,
    standardise: bool = True,
    assign_unassigned: bool = True,
    eps_percentile: float = 90.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster 2D (or multi-dimensional) data arranged in regular or non-globular
    patterns using density-seeded breadth-first traversal over an `eps`-radius
    neighbourhood graph.

    Parameters
    ----------
    X : np.ndarray
        Input array of shape (n_samples, n_features).
    eps : float or None, optional
        Neighbourhood radius. If None, estimated automatically via `estimate_epsilon`.
    min_samples : int, optional
        Minimum neighbours within `eps` (including the point itself) required to
        seed/expand a dense core region. Default is 4.
    standardise : bool, optional
        Whether to standardise features prior to distance computation so axes with
        different scales do not distort neighbourhood structure. Default is True.
    assign_unassigned : bool, optional
        If True, assign any sparse/border points not reached during expansion to
        their nearest cluster centroid so every point gets a non-negative label.
        If False, leave unclustered points as label `-1`. Default is True.
    eps_percentile : float, optional
        Percentile used when `eps` is estimated automatically. Default is 90.0.

    Returns
    -------
    labels : np.ndarray
        1D integer array of shape (n_samples,) with cluster assignments.
    centroids : np.ndarray
        2D float array of shape (n_clusters, n_features) containing cluster means.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D NumPy array.")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1.")
    if eps is not None and eps <= 0.0:
        raise ValueError("eps must be positive when provided.")

    n_samples, _ = X_arr.shape
    if n_samples == 1:
        return np.zeros(1, dtype=int), X_arr.copy()

    # Work on standardised coordinates for distance/graph construction if requested
    X_work = standardise_features(X_arr) if standardise else X_arr.copy()

    radius = (
        float(eps)
        if eps is not None
        else estimate_epsilon(X_work, min_samples=min_samples, percentile=eps_percentile)
    )

    # Pairwise distance matrix and adjacency lists within `radius`
    diff = X_work[:, np.newaxis, :] - X_work[np.newaxis, :, :]
    dist_matrix = np.linalg.norm(diff, axis=2)
    adjacency = [np.flatnonzero(dist_matrix[i] <= radius).tolist() for i in range(n_samples)]

    # Identify core points that have at least `min_samples` neighbours within `radius`
    is_core = [len(nbrs) >= min_samples for nbrs in adjacency]

    labels = np.full(n_samples, -1, dtype=int)
    current_cluster = 0

    # Expand connected components starting from unvisited core points
    for start_idx in range(n_samples):
        if labels[start_idx] != -1 or not is_core[start_idx]:
            continue

        labels[start_idx] = current_cluster
        queue: deque[int] = deque([start_idx])

        while queue:
            curr = queue.popleft()
            for nbr in adjacency[curr]:
                if labels[nbr] == -1:
                    labels[nbr] = current_cluster
                    # Only continue expanding through core points so bridges/noise
                    # do not overly merge distinct patterns
                    if is_core[nbr]:
                        queue.append(nbr)

        current_cluster += 1

    # Fallback if no point met `min_samples` for the chosen radius:
    # connect any points within `radius` as simple components
    if current_cluster == 0:
        visited = [False] * n_samples
        for start_idx in range(n_samples):
            if visited[start_idx]:
                continue
            visited[start_idx] = True
            labels[start_idx] = current_cluster
            queue = deque([start_idx])
            while queue:
                curr = queue.popleft()
                for nbr in adjacency[curr]:
                    if not visited[nbr]:
                        visited[nbr] = True
                        labels[nbr] = current_cluster
                        queue.append(nbr)
            current_cluster += 1

    n_clusters = max(current_cluster, 1)

    if assign_unassigned:
        unassigned_mask = labels == -1
        if np.any(unassigned_mask):
            # Compute initial centroids from assigned points (or all points if none assigned)
            assigned_mask = labels >= 0
            if np.any(assigned_mask):
                temp_centroids = _compute_cluster_centroids(X_work, labels, current_cluster)
            else:
                temp_centroids = np.mean(X_work, axis=0, keepdims=True)
                labels[:] = 0
                n_clusters = 1
                unassigned_mask = np.zeros(n_samples, dtype=bool)

            if np.any(unassigned_mask):
                # Assign remaining points to closest cluster centroid in `X_work`
                rem_pts = X_work[unassigned_mask]
                d_to_cent = np.linalg.norm(
                    rem_pts[:, np.newaxis, :] - temp_centroids[np.newaxis, :, :],
                    axis=2,
                )
                labels[unassigned_mask] = np.argmin(d_to_cent, axis=1)

    # Report centroids in the original coordinate space `X_arr`
    centroids = _compute_cluster_centroids(X_arr, labels, n_clusters)
    return labels, centroids