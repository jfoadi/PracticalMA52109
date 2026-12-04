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
    k: Optional[int] = None,
    min_cluster_size: int = 5,
    min_gap_ratio: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cluster separated two-dimensional groups using a minimum spanning tree.

    Unlike K-means, this method does not assume compact round clusters or
    require a cluster count. It builds a Euclidean minimum spanning tree and
    cuts unusually long edges. With ``k=None``, the largest multiplicative
    gap between consecutive tree-edge lengths determines the number of
    clusters. A candidate split is accepted only if every resulting group has
    at least ``min_cluster_size`` points and the edge-length ratio is at least
    ``min_gap_ratio``.

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
        Finite two-dimensional observations.
    k : int or None, default None
        Requested number of clusters. If None, infer it from the largest
        sufficiently large gap in the minimum spanning tree.
    min_cluster_size : int, default 5
        Minimum component size when inferring the number of clusters.
    min_gap_ratio : float, default 1.5
        Minimum ratio between consecutive edge lengths for an automatic cut.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Consecutive cluster labels, ordered by the first observation in each
        cluster.
    centroids : ndarray of shape (n_clusters, 2)
        Mean point of each resulting cluster.

    Raises
    ------
    TypeError
        If X is not a NumPy array.
    ValueError
        If the data or clustering parameters are invalid, or no clear split
        can be inferred.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("X must have shape (n_samples, 2).")
    if X.shape[0] < 2:
        raise ValueError("X must contain at least two samples.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values.")
    if not isinstance(min_cluster_size, (int, np.integer)) or min_cluster_size < 1:
        raise ValueError("min_cluster_size must be a positive integer.")
    if not np.isfinite(min_gap_ratio) or min_gap_ratio <= 1:
        raise ValueError("min_gap_ratio must be greater than 1.")
    if k is not None:
        if not isinstance(k, (int, np.integer)):
            raise TypeError("k must be an integer or None.")
        if k < 1 or k > X.shape[0]:
            raise ValueError("k must be between 1 and the number of samples.")

    # Prim's algorithm constructs the MST in O(n^2) time and O(n) extra space.
    n_samples = X.shape[0]
    in_tree = np.zeros(n_samples, dtype=bool)
    in_tree[0] = True
    nearest_distance = np.linalg.norm(X - X[0], axis=1)
    nearest_parent = np.zeros(n_samples, dtype=int)
    tree_edges = []

    for _ in range(n_samples - 1):
        candidates = np.where(in_tree, np.inf, nearest_distance)
        next_point = int(np.argmin(candidates))
        edge_length = float(candidates[next_point])
        tree_edges.append((int(nearest_parent[next_point]), next_point, edge_length))
        in_tree[next_point] = True

        distances = np.linalg.norm(X - X[next_point], axis=1)
        improves = (~in_tree) & (distances < nearest_distance)
        nearest_distance[improves] = distances[improves]
        nearest_parent[improves] = next_point

    sorted_edges = sorted(tree_edges, key=lambda edge: edge[2])

    def component_sizes(edges_to_keep: list[tuple[int, int, float]]) -> list[int]:
        parents = list(range(n_samples))
        sizes = [1] * n_samples

        def find(point: int) -> int:
            while parents[point] != point:
                parents[point] = parents[parents[point]]
                point = parents[point]
            return point

        for left, right, _ in edges_to_keep:
            root_left = find(left)
            root_right = find(right)
            if root_left != root_right:
                if sizes[root_left] < sizes[root_right]:
                    root_left, root_right = root_right, root_left
                parents[root_right] = root_left
                sizes[root_left] += sizes[root_right]

        return [sizes[index] for index in range(n_samples) if parents[index] == index]

    if k is None:
        best_gap_index = None
        best_gap_ratio = min_gap_ratio
        for index in range(len(sorted_edges) - 1):
            lower = sorted_edges[index][2]
            upper = sorted_edges[index + 1][2]
            if lower <= 0:
                continue
            gap_ratio = upper / lower
            if gap_ratio <= best_gap_ratio:
                continue
            if min(component_sizes(sorted_edges[:index + 1])) < min_cluster_size:
                continue
            best_gap_index = index
            best_gap_ratio = gap_ratio

        if best_gap_index is None:
            raise ValueError(
                "Could not infer separated clusters; provide k or lower min_gap_ratio."
            )
        edges_to_keep = sorted_edges[:best_gap_index + 1]
    else:
        # Keeping n-k tree edges leaves exactly k connected components.
        edges_to_keep = sorted_edges[:n_samples - k]

    # Build stable labels and the matching cluster means.
    parents = list(range(n_samples))
    sizes = [1] * n_samples

    def find_root(point: int) -> int:
        while parents[point] != point:
            parents[point] = parents[parents[point]]
            point = parents[point]
        return point

    for left, right, _ in edges_to_keep:
        root_left = find_root(left)
        root_right = find_root(right)
        if root_left != root_right:
            if sizes[root_left] < sizes[root_right]:
                root_left, root_right = root_right, root_left
            parents[root_right] = root_left
            sizes[root_left] += sizes[root_right]

    groups = {}
    for point in range(n_samples):
        root = find_root(point)
        groups.setdefault(root, []).append(point)
    ordered_groups = sorted(groups.values(), key=lambda group: group[0])

    labels = np.empty(n_samples, dtype=int)
    centroids = np.empty((len(ordered_groups), 2), dtype=float)
    for cluster_id, group in enumerate(ordered_groups):
        labels[group] = cluster_id
        centroids[cluster_id] = X[group].mean(axis=0)

    return labels, centroids
