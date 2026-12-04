###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

"""Clustering algorithms: K-means (manual and scikit-learn) and auto_kmeans."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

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


def _check_points(X: np.ndarray) -> None:
    """
    Raise an error unless X is a 2D NumPy array of finite numbers.

    Shared by silhouette_by_k() and auto_kmeans().
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
    if not np.isfinite(X).all():
        raise ValueError("X must not contain NaN or infinite values.")


def silhouette_by_k(
    X: np.ndarray,
    k_values: Sequence[int],
    random_state: Optional[int] = None,
) -> Dict[int, float]:
    """
    Silhouette score of the K-means clustering obtained for each k.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k_values : sequence of int
        Numbers of clusters to try. Each k must satisfy 2 <= k < n_samples,
        because the silhouette score needs at least 2 clusters.
    random_state : int or None

    Returns
    -------
    scores : dict
        Mapping from each k to its silhouette score (higher is better).

    Raises
    ------
    TypeError
        If X is not a NumPy array or a k is not an integer.
    ValueError
        If X is not 2D or has NaN/infinite values, k_values is empty or a k
        is out of range.
    """
    # Imported here and not at the top of the file because evaluation.py
    # imports this module: a top-level import would be circular.
    from .evaluation import silhouette_score_sklearn

    _check_points(X)
    if len(k_values) == 0:
        raise ValueError("k_values must contain at least one value.")
    for k in k_values:
        if not isinstance(k, (int, np.integer)):
            raise TypeError("Each k must be an integer.")
        if k < 2 or k >= X.shape[0]:
            raise ValueError("Each k must satisfy 2 <= k < number of samples.")

    scores: Dict[int, float] = {}
    for k in k_values:
        labels, _ = sklearn_kmeans(X, k, random_state=random_state)
        scores[k] = silhouette_score_sklearn(X, labels)
    return scores


def auto_kmeans(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 30,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    K-means with the number of clusters chosen automatically.

    Designed for data made of compact groups of points arranged in a regular
    pattern (for example a grid of blobs) when the number of groups is not
    known. K-means is run for every k from k_min to k_max and the k with the
    highest silhouette score is kept. Each run uses sklearn_kmeans(), which
    starts from several well-spread initial centroids and keeps the best
    result, so it does not get stuck in the poor solutions that the single
    random start of kmeans() often finds when there are many groups.

    The method works well when the spread of each group is clearly smaller
    than the distance between neighbouring groups (up to about 15% of it). It
    cannot return a single cluster (k_min >= 2); with strongly overlapping
    groups it may find fewer clusters than there are groups; and a few
    isolated stray points, far from every group, can end up as extra small
    clusters.

    The computation time grows quickly with the number of points, because the
    silhouette score compares every point with every other point: about 4
    seconds for 1200 points, 16 seconds for 4800 and 100 seconds for 12000.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k_min : int, default 2
        Smallest number of clusters tried (at least 2).
    k_max : int, default 30
        Largest number of clusters tried. It is reduced to n_samples - 1 if
        it is larger.
    random_state : int or None

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
        The number of clusters found is centroids.shape[0].

    Raises
    ------
    TypeError
        If X is not a NumPy array, or k_min or k_max is not an integer.
    ValueError
        If X is not 2D or has NaN/infinite values, k_min < 2, k_max < k_min,
        or there are too few samples.
    """
    _check_points(X)
    for value in (k_min, k_max):
        if not isinstance(value, (int, np.integer)):
            raise TypeError("k_min and k_max must be integers.")
    if k_min < 2:
        raise ValueError("k_min must be at least 2.")
    if k_max < k_min:
        raise ValueError("k_max must not be smaller than k_min.")
    k_max = min(k_max, X.shape[0] - 1)
    if k_max < k_min:
        raise ValueError("Not enough samples for the requested range of k.")

    scores = silhouette_by_k(X, list(range(k_min, k_max + 1)), random_state=random_state)
    best_k = k_min
    for k in scores:
        if scores[k] > scores[best_k]:
            best_k = k
    return sklearn_kmeans(X, best_k, random_state=random_state)