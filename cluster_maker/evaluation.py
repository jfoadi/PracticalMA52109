###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

from typing import List, Dict, Optional

import numpy as np
from sklearn.metrics import silhouette_score

from .algorithms import kmeans, sklearn_kmeans


def compute_inertia(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
) -> float:
    """
    Compute the within-cluster sum of squared distances (inertia).

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)

    Returns
    -------
    inertia : float
    """
    if X.shape[0] != labels.shape[0]:
        raise ValueError("X and labels must have the same number of samples.")

    distances = X - centroids[labels]
    sq_dist = np.sum(distances ** 2)
    return float(sq_dist)


def silhouette_score_sklearn(
    X: np.ndarray,
    labels: np.ndarray,
    sample_size: Optional[int] = None,
    random_state: Optional[int] = None,
) -> float:
    """
    Compute the silhouette score using scikit-learn.

    Parameters
    ----------
    sample_size : int or None, default None
        If provided, compute the score on a reproducible sample that includes
        at least one observation from every cluster.
    random_state : int or None
        Seed used to select the sample.

    Returns
    -------
    score : float
    """
    # Silhouette is only defined when there are at least 2 clusters
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        raise ValueError("Silhouette score requires at least 2 clusters.")

    if sample_size is not None:
        if isinstance(sample_size, (bool, np.bool_)) or not isinstance(
            sample_size, (int, np.integer)
        ):
            raise TypeError("sample_size must be an integer or None.")
        if sample_size < 2 or sample_size > len(X):
            raise ValueError("sample_size must be between 2 and the number of samples.")
        if sample_size < len(unique_labels):
            raise ValueError("sample_size must be at least the number of clusters.")

    if sample_size is None or sample_size == len(X):
        X_score = X
        labels_score = labels
    else:
        rng = np.random.RandomState(random_state)
        selected = [
            rng.choice(np.flatnonzero(labels == cluster_id))
            for cluster_id in unique_labels
        ]
        remaining_count = sample_size - len(selected)
        if remaining_count:
            remaining = np.setdiff1d(np.arange(len(X)), selected, assume_unique=False)
            selected.extend(
                rng.choice(remaining, size=remaining_count, replace=False).tolist()
            )
        X_score = X[selected]
        labels_score = labels[selected]

    return float(silhouette_score(X_score, labels_score))


def elbow_curve(
    X: np.ndarray,
    k_values: List[int],
    random_state: Optional[int] = None,
    use_sklearn: bool = True,
) -> Dict[int, float]:
    """
    Compute inertia values for multiple K values (elbow method).

    Parameters
    ----------
    X : ndarray
    k_values : list of int
    random_state : int or None
    use_sklearn : bool, default True
        If True, use scikit-learn KMeans; otherwise use manual kmeans.

    Returns
    -------
    inertia_dict : dict
        Mapping from k to inertia.
    """
    inertia_dict: Dict[int, float] = {}

    for k in k_values:
        if k <= 0:
            raise ValueError("All k values must be positive integers.")
        if use_sklearn:
            labels, centroids = sklearn_kmeans(X, k, random_state=random_state)
        else:
            labels, centroids = kmeans(X, k, random_state=random_state)
        inertia = compute_inertia(X, labels, centroids)
        inertia_dict[k] = inertia

    return inertia_dict