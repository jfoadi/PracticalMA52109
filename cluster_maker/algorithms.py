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

    return labels, centroids


def kmeans_plusplus_init(
    X: np.ndarray,
    k: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Initialise centroids with the k-means++ seeding strategy.

    The first centroid is drawn uniformly from X; each subsequent centroid is
    drawn with probability proportional to the squared distance from the
    nearest centroid already chosen. This spreads the initial centroids across
    the data and reduces the risk of convergence to a poor local minimum.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k : int
        Number of centroids.
    random_state : int or None

    Returns
    -------
    centroids : ndarray of shape (k, n_features)
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if k > X.shape[0]:
        raise ValueError("k cannot be larger than the number of samples.")

    rng = np.random.RandomState(random_state)
    centroids = [X[rng.randint(X.shape[0])]]
    sq_dist = np.sum((X - centroids[0]) ** 2, axis=1)
    for _ in range(1, k):
        probabilities = sq_dist / sq_dist.sum() if sq_dist.sum() > 0 else None
        centroids.append(X[rng.choice(X.shape[0], p=probabilities)])
        sq_dist = np.minimum(sq_dist, np.sum((X - centroids[-1]) ** 2, axis=1))
    return np.array(centroids, dtype=float)


def multistart_kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    K-means with k-means++ seeding, repeated from several starting points.

    The run with the smallest within-cluster sum of squares is retained.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k : int
        Number of clusters.
    n_init : int, default 10
        Number of independent initialisations.
    max_iter : int, default 300
        Maximum number of iterations per run.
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
    if n_init <= 0:
        raise ValueError("n_init must be a positive integer.")

    rng = np.random.RandomState(random_state)
    best_inertia = np.inf
    best_labels, best_centroids = None, None

    for _ in range(n_init):
        seed = rng.randint(np.iinfo(np.int32).max)
        centroids = kmeans_plusplus_init(X, k, random_state=seed)
        for _ in range(max_iter):
            labels = assign_clusters(X, centroids)
            new_centroids = update_centroids(X, labels, k, random_state=seed)
            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            if shift < tol:
                break
        labels = assign_clusters(X, centroids)
        inertia = float(np.sum((X - centroids[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia, best_labels, best_centroids = inertia, labels, centroids

    return best_labels, best_centroids


def auto_kmeans(
    X: np.ndarray,
    k_min: int = 2,
    k_max: Optional[int] = None,
    n_init: int = 10,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster data whose number of clusters is unknown.

    For every k from k_min to k_max, the data are clustered with
    ``multistart_kmeans``; the value of k giving the highest mean silhouette
    score is selected. This is suited to data arranged in regular patterns of
    compact, well-separated groups, such as lattices of point clouds.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k_min : int, default 2
        Smallest number of clusters considered (at least 2).
    k_max : int or None, default None
        Largest number of clusters considered. If None, it is set to
        min(30, n_samples // 10), so that each cluster contains on average at
        least ten points.
    n_init : int, default 10
        Number of initialisations per value of k.
    random_state : int or None

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
        The number of rows equals the selected number of clusters.
    """
    # Imported here because evaluation.py itself imports from this module.
    from .evaluation import silhouette_score_sklearn

    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if k_min < 2:
        raise ValueError("k_min must be at least 2.")
    if k_max is None:
        k_max = min(30, X.shape[0] // 10)
    k_max = min(k_max, X.shape[0] - 1)
    if k_max < k_min:
        raise ValueError("k_max must be at least k_min and smaller than the number of samples.")

    best_score = -np.inf
    best_labels, best_centroids = None, None
    for k in range(k_min, k_max + 1):
        labels, centroids = multistart_kmeans(X, k, n_init=n_init, random_state=random_state)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score_sklearn(X, labels)
        if score > best_score:
            best_score, best_labels, best_centroids = score, labels, centroids

    return best_labels, best_centroids