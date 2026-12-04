###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

"""
Clustering algorithms.

- K-means: a simple manual implementation (`kmeans`, built from
  `init_centroids`, `assign_clusters` and `update_centroids`) and a thin
  wrapper around scikit-learn (`sklearn_kmeans`).
- Minimum spanning tree clustering (`mst_clustering`): finds separated
  clusters of any shape, such as regular patterns of blobs, by cutting the
  longest edges of the data's minimum spanning tree. It can choose the
  number of clusters automatically.

All algorithms take a NumPy array of shape (n_samples, n_features) and
return (labels, centroids).
"""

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


def core_distances(X: np.ndarray, n_neighbours: int) -> np.ndarray:
    """
    Distance from each point to its n_neighbours-th nearest neighbour.

    Small in dense regions and large for isolated points. Computed one row
    at a time, so memory use grows linearly with the number of samples.
    """
    n_neighbours = min(n_neighbours, X.shape[0] - 1)
    core = np.zeros(X.shape[0])
    for i, point in enumerate(X):
        distances = np.linalg.norm(X - point, axis=1)
        # Index 0 of the partition is the point itself (distance 0)
        core[i] = np.partition(distances, n_neighbours)[n_neighbours]
    return core


def minimum_spanning_tree(
    X: np.ndarray,
    core: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Minimum spanning tree of the points in X (Prim's algorithm).

    Distances are Euclidean and computed one row at a time, so memory use
    grows linearly with the number of samples (time grows quadratically).
    If core distances are given, the mutual reachability distance
    max(core[i], core[j], d(i, j)) is used instead, which stops sparse
    "bridges" of points from linking separate clusters.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    core : ndarray of shape (n_samples,) or None, default None
        Core distances, e.g. from `core_distances`.

    Returns
    -------
    edges : ndarray of shape (n_samples - 1, 2)
        Indices of the two points joined by each edge.
    lengths : ndarray of shape (n_samples - 1,)
        Length of each edge.
    """
    n_samples = X.shape[0]

    def distances_from(i: int) -> np.ndarray:
        distances = np.linalg.norm(X - X[i], axis=1)
        if core is not None:
            distances = np.maximum(distances, np.maximum(core, core[i]))
        return distances

    in_tree = np.zeros(n_samples, dtype=bool)
    in_tree[0] = True
    # Distance from each point to the tree, and the tree point it is nearest
    best = distances_from(0)
    nearest = np.zeros(n_samples, dtype=int)

    edges = np.zeros((n_samples - 1, 2), dtype=int)
    lengths = np.zeros(n_samples - 1)
    for i in range(n_samples - 1):
        new = np.argmin(np.where(in_tree, np.inf, best))
        edges[i] = (nearest[new], new)
        lengths[i] = best[new]
        in_tree[new] = True

        distances = distances_from(new)
        closer = distances < best
        best[closer] = distances[closer]
        nearest[closer] = new
    return edges, lengths


class _DisjointSets:
    """Union-find structure that also tracks the size of each set."""

    def __init__(self, n_items: int):
        self.parent = list(range(n_items))
        self.size = [1] * n_items

    def find(self, i: int) -> int:
        """Return the representative of the set containing i."""
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        """Merge the sets containing a and b."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self.size[root_a] > self.size[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_a] = root_b
        self.size[root_b] += self.size[root_a]


def _connected_components(n_samples: int, edges: np.ndarray) -> np.ndarray:
    """Label the connected components of a graph, numbered from 0."""
    sets = _DisjointSets(n_samples)
    for a, b in edges:
        sets.union(a, b)
    roots = [sets.find(i) for i in range(n_samples)]
    return np.unique(roots, return_inverse=True)[1]


def _large_cluster_counts(
    n_samples: int,
    sorted_edges: np.ndarray,
    min_size: int,
) -> np.ndarray:
    """
    Number of components with at least min_size points when only the j
    shortest edges are kept, for every j from 0 to len(sorted_edges).

    The edges must be sorted from shortest to longest. All counts are
    found in a single pass by adding the edges one at a time.
    """
    sets = _DisjointSets(n_samples)
    large = n_samples if min_size <= 1 else 0
    counts = [large]
    for a, b in sorted_edges:
        root_a, root_b = sets.find(a), sets.find(b)
        size_a, size_b = sets.size[root_a], sets.size[root_b]
        large -= (size_a >= min_size) + (size_b >= min_size)
        large += (size_a + size_b) >= min_size
        sets.union(root_a, root_b)
        counts.append(large)
    return np.array(counts)


def _absorb_small_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    min_size: int,
) -> np.ndarray:
    """
    Merge clusters smaller than min_size into the cluster of the nearest
    point belonging to a large cluster, then renumber labels from 0.

    If no cluster reaches min_size, the labels are returned renumbered but
    otherwise unchanged.
    """
    sizes = np.bincount(labels)
    large = sizes[labels] >= min_size
    if large.all() or not large.any():
        return np.unique(labels, return_inverse=True)[1]

    labels = labels.copy()
    large_points = X[large]
    large_labels = labels[large]
    for i in np.flatnonzero(~large):
        distances = np.linalg.norm(large_points - X[i], axis=1)
        labels[i] = large_labels[np.argmin(distances)]
    return np.unique(labels, return_inverse=True)[1]


def mst_clustering(
    X: np.ndarray,
    n_clusters: Optional[int] = None,
    min_cluster_size: Optional[int] = None,
    max_clusters: int = 30,
    n_neighbours: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster data by cutting the longest edges of its minimum spanning tree.

    Points inside a cluster are linked by short edges, while the edges that
    bridge the gaps between clusters are the longest in the tree. Removing
    them splits the tree into clusters of any shape, so the method suits
    separated groups such as regular patterns of blobs, including elongated
    or skewed ones, where K-means boundaries cut through the groups.

    Clusters smaller than `min_cluster_size` (e.g. isolated outliers) are
    merged into the nearest larger cluster. If `n_clusters` is None, the
    number of clusters is chosen automatically as the one with the highest
    silhouette score among 2..max_clusters.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    n_clusters : int or None, default None
        Number of clusters to find. None selects it automatically.
    min_cluster_size : int or None, default None
        Smallest group kept as a cluster. None uses 2% of the samples
        (at least 5).
    max_clusters : int, default 30
        Largest number of clusters tried when n_clusters is None.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (n_clusters_found, n_features)

    Raises
    ------
    TypeError
        If X is not a NumPy array.
    ValueError
        If X is not 2D, has fewer than 2 samples, or the requested number
        of clusters cannot be formed.
    """
    # Imported here to avoid a circular import (evaluation imports this module)
    from .evaluation import silhouette_score_sklearn

    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("X must be 2D with at least 2 samples.")
    n_samples = X.shape[0]
    if n_clusters is not None and not 1 <= n_clusters <= n_samples:
        raise ValueError("n_clusters must be between 1 and n_samples.")
    if n_clusters == 1:
        return np.zeros(n_samples, dtype=int), X.mean(axis=0, keepdims=True)
    if min_cluster_size is None:
        min_cluster_size = max(5, n_samples // 200)

    core = core_distances(X, n_neighbours) if n_neighbours > 0 else None
    edges, lengths = minimum_spanning_tree(X, core)
    sorted_edges = edges[np.argsort(lengths)]  # shortest first
    counts = _large_cluster_counts(n_samples, sorted_edges, min_cluster_size)

    # For each achievable number of clusters, keep as many edges as possible
    # (i.e. make the fewest cuts) that still give that number
    wanted = [n_clusters] if n_clusters else range(2, max_clusters + 1)
    n_kept = {}
    for j in range(len(counts) - 1, -1, -1):
        if counts[j] in wanted and counts[j] not in n_kept:
            n_kept[counts[j]] = j

    def labels_keeping(j: int) -> np.ndarray:
        components = _connected_components(n_samples, sorted_edges[:j])
        return _absorb_small_clusters(X, components, min_cluster_size)

    if n_clusters is not None:
        if n_clusters not in n_kept:
            raise ValueError(
                f"Could not form {n_clusters} clusters of at least "
                f"{min_cluster_size} points; try a smaller min_cluster_size.")
        labels = labels_keeping(n_kept[n_clusters])
    elif n_kept:
        candidates = [labels_keeping(j) for j in n_kept.values()]
        scores = [silhouette_score_sklearn(X, c) for c in candidates]
        labels = candidates[int(np.argmax(scores))]
    else:
        # No split into 2 or more sizeable groups: one cluster
        labels = np.zeros(n_samples, dtype=int)

    centroids = np.array([X[labels == c].mean(axis=0)
                          for c in range(labels.max() + 1)])
    return labels, centroids