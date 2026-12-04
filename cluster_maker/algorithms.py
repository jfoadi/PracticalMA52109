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


def regular_pattern_clustering(
    X: np.ndarray,
    neighbor_scale: float = 6.0,
    min_cluster_fraction: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster separated, compact groups in two-dimensional point patterns.

    A radius graph is built using a radius equal to neighbor_scale
    multiplied by the median nearest-neighbour distance. Connected
    components form candidate clusters. Very small components are
    treated as fragments and assigned to the nearest cluster centroid.

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
        Two-dimensional observations.
    neighbor_scale : float, default 6.0
        Multiplier applied to the median nearest-neighbour distance.
    min_cluster_fraction : float, default 0.01
        Minimum fraction of all observations required for a component
        to be treated as a cluster.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Integer cluster label for every observation.
    centroids : ndarray of shape (n_clusters, 2)
        Mean position of each resulting cluster.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("X must have exactly two columns.")

    if X.shape[0] < 3:
        raise ValueError("X must contain at least three observations.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values.")

    if neighbor_scale <= 0:
        raise ValueError("neighbor_scale must be positive.")

    if not 0 < min_cluster_fraction < 1:
        raise ValueError("min_cluster_fraction must be between 0 and 1.")

    n_samples = X.shape[0]

    # Calculate distances between all pairs of observations
    differences = X[:, np.newaxis, :] - X[np.newaxis, :, :] #broadcasting to compute pairwise differences
    distances = np.linalg.norm(differences, axis=2)

    # Exclude each observation's distance to itself.
    np.fill_diagonal(distances, np.inf)

    # Estimate a suitable neighbourhood radius.
    nearest_distances = np.min(distances, axis=1)
    radius = float(np.median(nearest_distances) * neighbor_scale)

    # Initialise the disjoint-set (union-find) structure.
    parent = np.arange(n_samples)
    sizes = np.ones(n_samples, dtype=int)

    def find(item: int) -> int:
        """Find the root of an observation's connected component."""
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = int(parent[item])

        return item

    def union(first: int, second: int) -> None:
        """Join two connected components."""
        root_first = find(first)
        root_second = find(second)

        if root_first == root_second:
            return

        # Attach the smaller component to the larger one.
        if sizes[root_first] < sizes[root_second]:
            root_first, root_second = root_second, root_first

        parent[root_second] = root_first
        sizes[root_first] += sizes[root_second]

    # Find pairs of observations within the neighbourhood radius.
    edge_rows, edge_cols = np.where(
        np.triu(distances <= radius, k=1)
    )

    # Join all connected observations.
    for first, second in zip(edge_rows, edge_cols):
        union(int(first), int(second))

    # Collect observations belonging to each component.
    components: Dict[int, List[int]] = {}

    for sample_id in range(n_samples):
        root_id = find(sample_id)
        components.setdefault(root_id, []).append(sample_id)

    # Ignore components that are too small to be considered clusters.
    minimum_size = max(
        3,
        int(np.ceil(n_samples * min_cluster_fraction))
    )

    core_components = [
        members
        for members in components.values()
        if len(members) >= minimum_size
    ]

    if len(core_components) < 2:
        raise ValueError(
            "Fewer than two cluster cores were found. Try reducing "
            "neighbor_scale or min_cluster_fraction."
        )

    # Calculate the initial centroid of each cluster.
    core_centroids = np.array([
        X[members].mean(axis=0)
        for members in core_components
    ])

    labels = np.full(n_samples, -1, dtype=int)

    # Assign labels to observations in the main components.
    for cluster_id, members in enumerate(core_components):
        labels[members] = cluster_id

    # Assign small remaining components to their nearest core centroid.
    unassigned = np.flatnonzero(labels == -1)

    if len(unassigned):
        fragment_distances = np.linalg.norm(
            X[unassigned, np.newaxis, :]
            - core_centroids[np.newaxis, :, :],
            axis=2,
        )

        labels[unassigned] = np.argmin(
            fragment_distances,
            axis=1,
        )

    # Recalculate centroids using all assigned observations.
    centroids = np.vstack([
        X[labels == cluster_id].mean(axis=0)
        for cluster_id in range(len(core_components))
    ])

    return labels, centroids
