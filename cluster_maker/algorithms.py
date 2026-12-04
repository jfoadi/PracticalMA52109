###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

from typing import Any, Dict, List, Tuple, Optional, Sequence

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


def best_silhouette_kmeans(
    X: np.ndarray,
    k_values: Sequence[int],
    random_state: Optional[int] = None,
    silhouette_sample_size: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """
    Run K-means for each candidate k and return the result with the best
    silhouette score.

    Candidate values of 1 and n_samples are skipped because silhouette scores
    are undefined for a single cluster or when every sample is its own cluster.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")
    if len(X) < 3:
        raise ValueError("At least three samples are required.")

    requested_k_values = list(k_values)
    if not requested_k_values:
        raise ValueError("k_values must contain at least one candidate.")
    if any(
        isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
        for k in requested_k_values
    ):
        raise TypeError("All k_values must be integers.")

    candidates = list(dict.fromkeys(int(k) for k in requested_k_values))
    if any(k < 1 or k > len(X) for k in candidates):
        raise ValueError("Each k must be between 1 and the number of samples.")

    candidates = [k for k in candidates if 2 <= k < len(X)]
    if not candidates:
        raise ValueError("No candidate k permits a silhouette score.")

    from sklearn.metrics import pairwise_distances, silhouette_score

    from .evaluation import silhouette_score_sklearn

    best_result = None
    max_cached_distance_bytes = 64 * 1024 * 1024
    cache_distances = (
        silhouette_sample_size is None
        and len(X) ** 2 * np.dtype(np.float64).itemsize <= max_cached_distance_bytes
    )
    distances = None
    for k in candidates:
        labels, centroids = kmeans(X, k=k, random_state=random_state)
        n_clusters = len(np.unique(labels))
        if not 2 <= n_clusters < len(X):
            continue

        if cache_distances:
            if distances is None:
                distances = pairwise_distances(X)
            score = float(silhouette_score(distances, labels, metric="precomputed"))
        else:
            score = silhouette_score_sklearn(
                X,
                labels,
                sample_size=silhouette_sample_size,
                random_state=random_state,
            )
        if best_result is None or score > best_result[3]:
            best_result = (labels, centroids, k, score)

    if best_result is None:
        raise ValueError("K-means produced no clustering with a defined silhouette score.")

    return best_result


def silhouette_by_projection_angle(
    X: np.ndarray,
    k_values: Sequence[int],
    angles: Optional[Sequence[float]] = None,
    random_state: Optional[int] = None,
    silhouette_sample_size: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Find the best K-means silhouette score for each 1D projection angle.

    Angles are in degrees. By default, directions from 0 through 179 degrees
    are evaluated because a projection direction is equivalent after 180
    degrees. The returned arrays contain angles, best silhouette scores, and
    corresponding k values. A constant projection has a NaN score and k=-1.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("X must be a two-dimensional array with exactly two features.")
    if len(X) < 3:
        raise ValueError("At least three samples are required.")

    angle_values = (
        np.arange(180, dtype=float)
        if angles is None
        else np.asarray(list(angles), dtype=float)
    )
    if angle_values.ndim != 1 or len(angle_values) == 0:
        raise ValueError("angles must contain at least one angle.")
    if not np.all(np.isfinite(angle_values)):
        raise ValueError("All angles must be finite.")

    k_candidates = list(k_values)
    if not k_candidates:
        raise ValueError("k_values must contain at least one candidate.")
    if any(
        isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
        for k in k_candidates
    ):
        raise TypeError("All k_values must be integers.")
    if any(k < 1 or k > len(X) for k in k_candidates):
        raise ValueError("Each k must be between 1 and the number of samples.")

    scores = np.full(len(angle_values), np.nan, dtype=float)
    best_ks = np.full(len(angle_values), -1, dtype=int)
    data_scale = np.linalg.norm(np.ptp(X, axis=0))
    for angle_index, angle in enumerate(angle_values):
        radians = np.deg2rad(angle)
        direction = np.array([np.cos(radians), np.sin(radians)])
        projected = (X @ direction).reshape(-1, 1)
        if (
            data_scale == 0
            or np.ptp(projected)
            <= 8 * np.finfo(float).eps * data_scale
        ):
            continue

        _, _, best_k, best_score = best_silhouette_kmeans(
            projected,
            k_values=k_candidates,
            random_state=random_state,
            silhouette_sample_size=(
                min(silhouette_sample_size, len(projected))
                if silhouette_sample_size is not None
                else None
            ),
        )
        scores[angle_index] = best_score
        best_ks[angle_index] = best_k

    return angle_values, scores, best_ks


def projection_product_kmeans(
    X: np.ndarray,
    k_values: Sequence[int],
    random_state: Optional[int] = None,
    silhouette_sample_size: Optional[int] = None,
    min_angle_separation: float = 10.0,
    coarse_angle_step: int = 10,
    refine_radius: int = 10,
    max_refine_peaks: int = 4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Cluster 2D data by combining the best 1D clusterings from two directions.

    A coarse angular sweep is refined around its strongest local maxima. The
    primary direction has the highest silhouette score in the refined profile.
    The secondary direction is the best local maximum more than
    min_angle_separation degrees away from the primary.
    """
    if not np.isfinite(min_angle_separation) or not 0 <= min_angle_separation <= 90:
        raise ValueError("min_angle_separation must be between 0 and 90 degrees.")
    if (
        isinstance(coarse_angle_step, bool)
        or not isinstance(coarse_angle_step, (int, np.integer))
        or coarse_angle_step <= 0
        or 180 % coarse_angle_step != 0
    ):
        raise ValueError("coarse_angle_step must be a positive divisor of 180.")
    if (
        isinstance(refine_radius, bool)
        or not isinstance(refine_radius, (int, np.integer))
        or not 0 <= refine_radius <= 90
    ):
        raise ValueError("refine_radius must be between 0 and 90 degrees.")
    if (
        isinstance(max_refine_peaks, bool)
        or not isinstance(max_refine_peaks, (int, np.integer))
        or max_refine_peaks < 2
    ):
        raise ValueError("max_refine_peaks must be at least 2.")
    k_candidates = list(k_values)
    if not k_candidates:
        raise ValueError("k_values must contain at least one candidate.")

    coarse_angles = np.arange(0, 180, coarse_angle_step, dtype=float)
    coarse_angles, coarse_scores, _ = silhouette_by_projection_angle(
        X,
        k_values=k_candidates,
        angles=coarse_angles,
        random_state=random_state,
        silhouette_sample_size=silhouette_sample_size,
    )

    coarse_valid = np.flatnonzero(np.isfinite(coarse_scores))
    if len(coarse_valid) == 0:
        raise ValueError("No projection angle produced a valid silhouette score.")

    def find_local_maxima(values: np.ndarray) -> List[int]:
        maxima = []
        valid = np.flatnonzero(np.isfinite(values))
        for index in valid:
            previous_score = values[(index - 1) % len(values)]
            next_score = values[(index + 1) % len(values)]
            score = values[index]
            if (
                np.isfinite(previous_score)
                and np.isfinite(next_score)
                and score >= previous_score
                and score >= next_score
                and (score > previous_score or score > next_score)
            ):
                maxima.append(int(index))
        return maxima

    coarse_peaks = find_local_maxima(coarse_scores)
    if not coarse_peaks:
        coarse_peaks = [int(coarse_valid[np.argmax(coarse_scores[coarse_valid])])]

    ranked_peaks = sorted(
        coarse_peaks,
        key=lambda index: coarse_scores[index],
        reverse=True,
    )[:max_refine_peaks]
    primary_coarse_index = int(coarse_valid[np.argmax(coarse_scores[coarse_valid])])
    if primary_coarse_index not in ranked_peaks:
        ranked_peaks[-1] = primary_coarse_index

    refined_angles = set(coarse_angles.tolist())
    for index in ranked_peaks:
        center = int(coarse_angles[index])
        refined_angles.update(
            float((center + offset) % 180)
            for offset in range(-refine_radius, refine_radius + 1)
        )

    angles = np.array(sorted(refined_angles), dtype=float)
    fine_angles = np.setdiff1d(angles, coarse_angles)
    if len(fine_angles):
        fine_angles, fine_scores, _ = silhouette_by_projection_angle(
            X,
            k_values=k_candidates,
            angles=fine_angles,
            random_state=random_state,
            silhouette_sample_size=silhouette_sample_size,
        )
    else:
        fine_scores = np.empty(0, dtype=float)

    score_by_angle = dict(zip(coarse_angles.tolist(), coarse_scores.tolist()))
    score_by_angle.update(zip(fine_angles.tolist(), fine_scores.tolist()))
    scores = np.array([score_by_angle[angle] for angle in angles])

    valid_indices = np.flatnonzero(np.isfinite(scores))
    if len(valid_indices) == 0:
        raise ValueError("No refined projection angle produced a valid silhouette score.")

    primary_index = int(valid_indices[np.argmax(scores[valid_indices])])
    primary_angle = angles[primary_index]
    local_maxima = find_local_maxima(scores)

    candidate_indices = []
    for index in local_maxima:
        angle_difference = abs(angles[index] - primary_angle) % 180
        angle_distance = min(angle_difference, 180 - angle_difference)
        if angle_distance > min_angle_separation:
            candidate_indices.append(index)
    if not candidate_indices:
        raise ValueError(
            "No local-maximum projection is more than "
            f"{min_angle_separation:g} degrees from the best direction."
        )

    secondary_index = max(candidate_indices, key=lambda index: scores[index])

    def cluster_at_angle(angle: float) -> Dict[str, Any]:
        radians = np.deg2rad(angle)
        direction = np.array([np.cos(radians), np.sin(radians)])
        projected = (X @ direction).reshape(-1, 1)
        labels, centroids, k, score = best_silhouette_kmeans(
            projected,
            k_values=k_candidates,
            random_state=random_state,
            silhouette_sample_size=(
                min(silhouette_sample_size, len(projected))
                if silhouette_sample_size is not None
                else None
            ),
        )
        return {
            "angle": float(angle),
            "labels": labels,
            "centroids": centroids,
            "k": k,
            "silhouette": score,
        }

    primary = cluster_at_angle(float(primary_angle))
    secondary = cluster_at_angle(float(angles[secondary_index]))
    label_pairs = np.column_stack((primary["labels"], secondary["labels"]))
    _, combined_labels = np.unique(label_pairs, axis=0, return_inverse=True)

    return combined_labels, {
        "primary": primary,
        "secondary": secondary,
        "n_clusters": int(len(np.unique(combined_labels))),
    }