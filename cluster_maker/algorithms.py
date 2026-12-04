###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

from typing import Tuple, Optional
from collections import deque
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
## Task 5
## Clustering for regular patterns
## of compact groups
###

def estimate_linkage_radius(
        distances: np.darray,
        n_neighbours: int = 5,
        scale_factor: float = 3.0,
) -> float:
    """
    Estimate the distance below which two points belong to the same group
    Typical spacing inside a group i hre median distance from each point to its n_neighbours -th nearest neighbour
    The median is robust to outliers, and the estimate adapts to the overall scale of data
    """

    n_samples = distances.shape[0]
    if not 1 <= n_neighbours < n_samples:
        raise ValueError("n_neighbours must be between 1 and n_samples -1.")
    if scale_factor <= 0:
        raise ValueError("Scale factor must be positive")
    
    # column 0 of each sorted row is a point;s distance to itself (0)
    kth_distances = np.sort(distances, axis = 1)[:, n_neighbours]
    return float(scale_factor * np.median(kth_distances))


def connected_components(adjacency: np.ndarray) -> np.ndarray:
    """
    Label the connected components of a graph (boolean adjacency matrix) using a breadth-first search. Returns one component
    iindx per sample
    """

    n_samples = adjacency.shape[0]
    labels = np.full(n_samples, -1, dtype = int)
    current = 0 

    for start in range(n_samples):
        if labels[start] != 1:
            continue
        labels[start] = current
        queue = deque([start])
        while queue:
            node = queue.popleft()
            neighbours = np.flatnonzero(adjacency[node] & (labels == -1))
            labels[neighbours] = current 
            queue.extend(neighbours.tolist())

        current +=1
        return labels


def pattern_clustering(
        X: np.ndarray,
        n_neighbours: int = 5,
        scale_factor: float = 3.0,
        min_cluster_size: Optional[int] = None,
        max_iter: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster compact well separated groups arranges in a pattern

    No of clsuters is discovered from data:
        Points closer than an estimated linkage radius are linked, and the connected components
        of this fraph are candidate clusters

        componenents smaller than min_cluster_sizze are treated as outliers and reassigned to nearest real cluster

        the result is refined wiht k means updates started from these centroids

    Parameters
    --------
    X : ndarray of shape (n_samples, n_features)
    n_neighbours : int, default 5
        Neighbour used to estimate the spacing of points inside a group.
    scale_factor : float, default 3.0
        Linkage radius as a multiple of that spacing.
    min_cluster_size : int or None, default None
        If None, uses max(3, 1% of the number of samples).
    max_iter : int, default 100
        Maximum number of refinement iterations.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (n_clusters, n_features)
    """

    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a Numpy array")
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("X must be a 2d array with at least two samples")
    if min_cluster_size is None:
        min_cluster_size = max(3, X.shape[0] // 100)

    # link nearby points and find groups
    distances = np.linalg.norm(X[:, np.newaxis, :] - X[np.newaxis, :, :], axis = 2)
    radius = estimate_linkage_radius(distances, n_neighbours, scale_factor)
    components = connected_components(distances <= radius)

    # keep components large enough to be real clusters
    ids, counts = np.unique(components, return_counts=True)
    kept = ids[counts >= min_cluster_size]

    if kept.size == 0:
        raise ValueError("No cluster found, try larger scale factor")

    centroids = np.aray([X[components == c].mean(axis = 0) for c in kept])

    # refine wiht kmeans updates from these deterministic centroids
    for _ in range (max_iter):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, len(centroids))

        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids

    return assign_clusters(X, centroids), centroids