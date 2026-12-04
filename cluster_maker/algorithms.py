###
## cluster_maker
## Pavlo Shkuropatskyi - University of Bath
## December 2026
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


def _validate_feature_matrix(X: np.ndarray) -> np.ndarray:
    """Validate that X is a non-empty, finite 2D NumPy array of floats."""
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError(f"X must be a 2D array, got {X.ndim}D.")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be non-empty.")
    X_float = X.astype(float, copy=False)
    if not np.all(np.isfinite(X_float)):
        raise ValueError("X must contain only finite numerical values (no NaN or inf).")
    return X_float


def compute_density_peaks(
    X: np.ndarray,
    cutoff_distance: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute local Gaussian density (rho), minimum distance to a higher-density
    point (delta), and nearest higher-density neighbour indices (nearest_higher).

    Uses only NumPy and the Python standard library.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Input coordinates (typically 2D point patterns).
    cutoff_distance : float or None, default None
        Gaussian kernel bandwidth d_c. When None, estimated adaptively from the
        median m-th nearest-neighbour distance so the method is scale-invariant.

    Returns
    -------
    rho : ndarray of shape (n_samples,)
        Local Gaussian kernel density for each sample.
    delta : ndarray of shape (n_samples,)
        Distance from each sample to its nearest neighbour of higher density.
    nearest_higher : ndarray of shape (n_samples,)
        Index of the nearest higher-density sample for density-chain assignment.
    """
    X_arr = _validate_feature_matrix(X)
    n_samples = X_arr.shape[0]

    if n_samples == 1:
        return np.ones(1, dtype=float), np.zeros(1, dtype=float), np.zeros(1, dtype=int)

    diff = X_arr[:, np.newaxis, :] - X_arr[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=2)

    if cutoff_distance is None:
        sorted_dists = np.sort(distances, axis=1)
        m_neighbour = max(1, min(10, n_samples // 3))
        dc = float(np.median(sorted_dists[:, m_neighbour]) * 1.8)
        if dc <= 0.0:
            positive = distances[distances > 0.0]
            dc = float(np.percentile(positive, 5)) if positive.size > 0 else 1e-6
    else:
        if isinstance(cutoff_distance, bool) or not isinstance(
            cutoff_distance, (int, float, np.floating, np.integer)
        ):
            raise TypeError("cutoff_distance must be a positive real number or None.")
        dc = float(cutoff_distance)
        if not np.isfinite(dc) or dc <= 0.0:
            raise ValueError("cutoff_distance must be strictly positive and finite.")

    # Gaussian kernel density (subtract self-contribution of 1.0)
    rho = np.sum(np.exp(-((distances / dc) ** 2)), axis=1) - 1.0

    # Deterministic ordering from highest to lowest density
    density_order = np.argsort(-rho, kind="mergesort")
    delta = np.zeros(n_samples, dtype=float)
    nearest_higher = np.zeros(n_samples, dtype=int)

    for rank in range(1, n_samples):
        idx = int(density_order[rank])
        higher_indices = density_order[:rank]
        dists_to_higher = distances[idx, higher_indices]
        best_pos = int(np.argmin(dists_to_higher))
        delta[idx] = float(dists_to_higher[best_pos])
        nearest_higher[idx] = int(higher_indices[best_pos])

    # Global density maximum receives the largest separation scale
    top_idx = int(density_order[0])
    nearest_higher[top_idx] = top_idx
    delta[top_idx] = float(max(np.max(delta[density_order[1:]]), np.max(distances[top_idx])))

    return rho, delta, nearest_higher


def density_peak_clustering(
    X: np.ndarray,
    k: Optional[int] = None,
    cutoff_distance: Optional[float] = None,
    refine: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster regular or arbitrary multi-blob 2D patterns via Density Peaks.

    Standard K-means with random initialisation frequently gets trapped in poor
    local minima on multi-cluster lattices (merging adjacent grid blobs while
    splitting others) and requires knowing k in advance. Density Peaks locates
    every cluster centre directly as a point with high local density (rho) and
    large separation from any denser point (delta), automatically estimating k
    from the sharpest multiplicative drop in gamma = rho * delta when k is None.

    Uses only existing cluster_maker routines, NumPy, and the standard library.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Input feature matrix.
    k : int or None, default None
        Number of clusters. If None, k is selected automatically from the
        largest ratio gap in the sorted decision scores gamma = rho * delta.
    cutoff_distance : float or None, default None
        Optional Gaussian kernel bandwidth passed to compute_density_peaks.
    refine : bool, default False
        If True, follow density-chain assignment with Voronoi refinement using
        assign_clusters and update_centroids.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Integer cluster labels in 0..(k - 1).
    centroids : ndarray of shape (k, n_features)
        Cluster centroids computed via update_centroids.
    """
    X_arr = _validate_feature_matrix(X)
    n_samples = X_arr.shape[0]

    if k is not None:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise TypeError("k must be a positive integer or None.")
        k = int(k)
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if k > n_samples:
            raise ValueError("k cannot be larger than the number of samples.")

    if k == 1 or n_samples == 1:
        labels = np.zeros(n_samples, dtype=int)
        centroids = update_centroids(X_arr, labels, 1)
        return labels, centroids

    if k == n_samples:
        labels = np.arange(n_samples, dtype=int)
        return labels, X_arr.copy()

    rho, delta, nearest_higher = compute_density_peaks(X_arr, cutoff_distance=cutoff_distance)

    # Suppress isolated low-density outliers so 1-2 point noise specks cannot
    # inflate gamma = rho * delta and masquerade as genuine cluster centres.
    median_rho = float(np.median(rho))
    dense_mask = rho >= (0.2 * median_rho)
    min_needed = k if k is not None else min(3, n_samples)
    if median_rho > 0.0 and int(np.sum(dense_mask)) >= min_needed:
        effective_rho = np.where(dense_mask, rho, 0.0)
    else:
        effective_rho = rho

    gamma = effective_rho * delta
    peak_order = np.argsort(-gamma, kind="mergesort")

    if k is None:
        positive_peaks = int(np.sum(gamma > 0.0))
        max_k = min(max(2, n_samples // 4), 50, max(2, positive_peaks - 1), n_samples - 1)
        top_gamma = gamma[peak_order[: max_k + 1]]
        ratios = top_gamma[1:max_k] / np.maximum(top_gamma[2 : max_k + 1], 1e-12)
        k = int(np.argmax(ratios) + 2)

    peaks = peak_order[:k]
    labels = np.full(n_samples, -1, dtype=int)
    for cluster_id, peak_idx in enumerate(peaks):
        labels[int(peak_idx)] = cluster_id

    # Assign remaining points in decreasing density order along density chains
    density_order = np.argsort(-rho, kind="mergesort")
    for idx in density_order:
        sample_idx = int(idx)
        if labels[sample_idx] == -1:
            labels[sample_idx] = labels[int(nearest_higher[sample_idx])]

    centroids = update_centroids(X_arr, labels, k)

    if refine:
        for _ in range(100):
            new_labels = assign_clusters(X_arr, centroids)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            centroids = update_centroids(X_arr, labels, k)

    return labels, centroids