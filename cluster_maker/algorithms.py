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

def minimum_spanning_tree(X: np.ndarray) -> np.ndarray:
    """
    Construct a minimum spanning tree using Prim's algorithm.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Numerical observations.

    Returns
    -------
    edges : ndarray of shape (n_samples - 1, 3)
        Each row contains two observation indices and the
        Euclidean distance between those observations.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty two-dimensional array.")

    X = X.astype(float)

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite numerical values.")

    n_samples = X.shape[0]

    # Track which observations have already been added to the tree.
    visited = np.zeros(n_samples, dtype=bool)

    # Store the shortest known distance from each observation
    # to any observation already included in the tree.
    min_distances = np.full(n_samples, np.inf)

    # Store the index of the observation providing that connection.
    parents = np.full(n_samples, -1, dtype=int)

    # Begin with the first observation. Its distance is set to zero
    # so that it is selected during the first iteration.
    min_distances[0] = 0.0

    edges = []

    for _ in range(n_samples):

        # Select the unvisited observation with the shortest
        # connection to the existing tree.
        candidates = np.where(visited, np.inf, min_distances)
        current = int(np.argmin(candidates))

        # The starting observation has no parent, so it does not
        # contribute an edge to the spanning tree.
        if parents[current] != -1:
            edges.append([
                parents[current],
                current,
                min_distances[current]
            ])

        visited[current] = True

        # Calculate Euclidean distances from the newly added
        # observation to every observation in the dataset.
        distances = np.linalg.norm(X - X[current], axis=1)

        # Update an unvisited observation only if the new connection
        # is shorter than its previously recorded connection.
        improved = (~visited) & (distances < min_distances)

        min_distances[improved] = distances[improved]
        parents[improved] = current

    return np.asarray(edges, dtype=float).reshape(-1, 3)


def mst_clustering(
    X: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform single-linkage clustering using a minimum spanning tree.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Numerical observations.
    k : int
        Number of clustersto identify.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster membership of each observation.
    centroids : ndarray of shape (k, n_features)
        Mean coordinates of observations in each cluster.
    """
    # Construct the tree using only NumPy operations.
    edges = minimum_spanning_tree(X)
    n_samples = X.shape[0]

    # Validate the requested number of clusters.
    if not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")

    if k < 1 or k > n_samples:
        raise ValueError(
            "k must be between 1 and the number of samples."
        )

    # Sort edges by increasing Euclidean distance.
    # Longer edges may represent connections between distinct groups.
    order = np.argsort(edges[:, 2])
    sorted_edges = edges[order]

    if k is None:

        if n_samples <= 2:
            k = 1

        else:
            # A large increase between consecutive edge lengths
            # may indicate a transition from within-cluster
            # connections to between-cluster connections.
            gaps = np.diff(sorted_edges[:, 2])

            if np.allclose(gaps, 0):
                k = 1
            else:
                split = int(np.argmax(gaps)) + 1

                # A tree with n observations and n-k retained
                # edges consists of k connected components.
                k = n_samples - split

    # Remove the k-1 longest edges by retaining only the
    # n_samples-k shortest edges.
    retained_edges = sorted_edges[:n_samples - k]

    # Represent the remaining tree as an adjacency list.
    # Each observation stores the indices of its neighbours.
    neighbours = [[] for _ in range(n_samples)]

    for edge in retained_edges:
        first, second = int(edge[0]), int(edge[1])

        # Connections are undirected, so store both directions.
        neighbours[first].append(second)
        neighbours[second].append(first)

    # A label of -1 indicates an observation that has not
    # yet been assigned to a connected component.
    labels = np.full(n_samples, -1, dtype=int)

    cluster_id = 0

    # Identify connected components using depth-first search.
    # Every observation reachable through the retained edges
    # belongs to the same cluster.
    for start in range(n_samples):

        if labels[start] != -1:
            continue

        stack = [start]
        labels[start] = cluster_id

        while stack:
            current = stack.pop()

            for neighbour in neighbours[current]:

                if labels[neighbour] == -1:
                    labels[neighbour] = cluster_id
                    stack.append(neighbour)

        cluster_id += 1

    # Reuse the existing package function to calculate centroids.
    # These centroids describe the resulting clusters but are not
    # used to determine cluster membership.
    centroids = update_centroids(X, labels, k)

    return labels, centroids