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

###
## Creating two new definitions dbscan and density_cluster
## Katherine Hall - University of Bath
## December 4 2026
###

# DBSCAN finds dense regions by connecting points that lie within eps of
# enough nearby points. It supports arbitrary-shaped clusters and marks
# sparse points as noise (-1).
def dbscan(
    X: np.ndarray,
    eps: float = 0.1,
    min_samples: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Density-Based Spatial Clustering of Applications with Noise (DBSCAN).

    Clusters two-dimensional or multi-dimensional data based on spatial density.
    Capable of discovering clusters of arbitrary shapes and regular geometric
    patterns (e.g., concentric rings, spirals, interlocking arcs) while identifying noise.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Input data array containing feature vectors.
    eps : float, default 0.1
        The maximum Euclidean distance between two samples for one to be considered
        as in the neighborhood of the other.
    min_samples : int, default 5
        The minimum number of samples in a neighborhood for a point to be considered
        as a core point.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster assignments for each point. Noisy or outlier points are assigned label -1.
    centroids : ndarray of shape (n_clusters, n_features)
        The mean spatial coordinates (centroids) of each identified cluster (excluding noise).
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a 2D NumPy array.")
    if eps <= 0:
        raise ValueError("eps must be a positive number.")
    if min_samples <= 0:
        raise ValueError("min_samples must be a positive integer.")

    n_samples = X.shape[0]
    if n_samples == 0:
        return np.array([], dtype=int), np.empty((0, X.shape[1]))

    labels = np.full(n_samples, -1, dtype=int)

    #Vectorised computation of pairwise Euclidean distance matrix
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    dist_matrix = np.linalg.norm(diff, axis=2)

    #Finds the epsilon-neighborhood points for each sample
    neighbors = [np.flatnonzero(dist_matrix[i] <= eps) for i in range(n_samples)]

    cluster_id = 0
    visited = np.zeros(n_samples, dtype=bool)

    for i in range(n_samples):
        if visited[i]:
            continue
        visited[i] = True

        nbrs = neighbors[i]
        if len(nbrs) < min_samples:
            labels[i] = -1  # Mark as noise
        else:
            labels[i] = cluster_id
            seed_set = list(nbrs)
            seed_set.remove(i)

            idx = 0
            while idx < len(seed_set):
                q = seed_set[idx]
                if not visited[q]:
                    visited[q] = True
                    q_nbrs = neighbors[q]
                    if len(q_nbrs) >= min_samples:
                        for n in q_nbrs:
                            if n not in seed_set:
                                seed_set.append(n)
                if labels[q] == -1:
                    labels[q] = cluster_id
                idx += 1
            cluster_id += 1

    #Calculates the centroids for valid clusters (excluding noise -1)
    unique_labels = np.unique(labels)
    valid_labels = unique_labels[unique_labels != -1]

    if len(valid_labels) > 0:
        centroids = np.array([X[labels == l].mean(axis=0) for l in valid_labels])
    else:
        centroids = np.empty((0, X.shape[1]))

    return labels, centroids


# density_cluster chooses eps automatically from k-nearest-neighbour distances
#when no radius is provided, then uses dbscan to find and label the clusters.

def density_cluster(
    X: np.ndarray,
    eps: Optional[float] = None,
    min_samples: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Adaptive density-based spatial clustering for complex geometric patterns.

    Automatically estimates the optimal epsilon neighborhood radius from the
    k-nearest neighbor distance distribution if eps is set to None.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Input data array.
    eps : float or None, default None
        Neighborhood distance. If None, auto-estimated via k-NN distances.
    min_samples : int, default 5
        Minimum neighborhood density required to form a cluster core.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster assignments (-1 for noise).
    centroids : ndarray of shape (n_clusters, n_features)
        Coordinates of cluster centroids (excluding noise).
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a 2D NumPy array.")

    if eps is not None and eps <= 0:
        raise ValueError("eps must be a positive number.")
    if min_samples <= 0:
        raise ValueError("min_samples must be a positive integer.")

    # Automatically estimate an epsilon from the k-nearest-neighbour
    #distance curve.  The largest departure from the straight line joining
    #the ends of the curve is a useful density threshold for regular patterns.
    if eps is None:
        n_samples = X.shape[0]
        if n_samples == 0:
            return np.array([], dtype=int), np.empty((0, X.shape[1]))

        diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist_matrix, np.inf)

        kth = min(min_samples - 1, n_samples - 1)
        k_dists = np.partition(dist_matrix, kth, axis=1)[:, kth]
        k_dists = np.sort(k_dists)

        if n_samples < 3:
            eps = float(k_dists[-1])
        else:
            positive = k_dists[k_dists > 0]
            if len(positive) == 0:
                eps = 1e-12
            else:
                curve = np.log1p(positive)
                x = np.linspace(0.0, 1.0, len(curve))
                line = curve[0] + x * (curve[-1] - curve[0])
                departure = np.abs(curve - line)
                knee_index = int(np.argmax(departure))
                eps = float(np.exp(curve[knee_index]) - 1.0)

                #making sure the against a knee chosen far below the local point spacing.
                positive_distances = dist_matrix[np.isfinite(dist_matrix)]
                positive_distances = positive_distances[positive_distances > 0]
                if positive_distances.size:
                    eps = max(eps, float(np.percentile(k_dists, 10)))

    return dbscan(X, eps=eps, min_samples=min_samples)