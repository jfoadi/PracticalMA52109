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



def grid_clustering(
    X: np.ndarray,
    grid_size: float = 0.5,
    min_points: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Clusters 2D data arranged in regular patterns using a grid-based density approach.
    Uses only NumPy and standard library.
    """
    if X.shape[1] != 2:
        raise ValueError("This algorithm only supports 2D data.")

    x_min, y_min = X.min(axis=0)
    x_bins = np.floor((X[:, 0] - x_min) / grid_size).astype(int)
    y_bins = np.floor((X[:, 1] - y_min) / grid_size).astype(int)
    
    cell_ids = [f"{x}_{y}" for x, y in zip(x_bins, y_bins)]
    unique_cells, counts = np.unique(cell_ids, return_counts=True)
    dense_cells = set(unique_cells[counts >= min_points])
    
    labels = np.full(X.shape[0], -1)
    current_cluster = 0
    
    def get_neighbors(cell_str):
        x, y = map(int, cell_str.split('_'))
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                neighbor_str = f"{x+dx}_{y+dy}"
                if neighbor_str in dense_cells:
                    neighbors.append(neighbor_str)
        return neighbors

    visited_cells = set()
    
    for cell in dense_cells:
        if cell in visited_cells:
            continue
        queue = [cell]
        cluster_cells = []
        visited_cells.add(cell)
        
        while queue:
            current_cell = queue.pop(0)
            cluster_cells.append(current_cell)
            for neighbor in get_neighbors(current_cell):
                if neighbor not in visited_cells:
                    visited_cells.add(neighbor)
                    queue.append(neighbor)
        
        for i, c_id in enumerate(cell_ids):
            if c_id in cluster_cells:
                labels[i] = current_cluster
        current_cluster += 1

    centroids = []
    for i in range(current_cluster):
        cluster_points = X[labels == i]
        if len(cluster_points) > 0:
            centroids.append(cluster_points.mean(axis=0))
    
    centroids = np.array(centroids)
    
    if len(centroids) > 0:
        for i in range(len(X)):
            if labels[i] == -1:
                distances = np.linalg.norm(X[i] - centroids, axis=1)
                labels[i] = np.argmin(distances)
    else:
        labels = np.zeros(X.shape[0], dtype=int)
        centroids = np.array([X.mean(axis=0)])

    return labels, centroids