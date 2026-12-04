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
) -> float:
    """
    Compute the silhouette score using scikit-learn.

    Returns
    -------
    score : float
    """
    # Silhouette is only defined when there are at least 2 clusters
    if len(np.unique(labels)) < 2:
        raise ValueError("Silhouette score requires at least 2 clusters.")
    return float(silhouette_score(X, labels))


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


def adjusted_rand_index(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
) -> float:
    """
    Agreement between two clusterings of the same samples (adjusted Rand index).

    Counts the pairs of samples that both clusterings put together or both put
    apart, corrected for the agreement expected by chance. The cluster numbering
    does not matter: identical partitions score 1, unrelated ones about 0.

    Parameters
    ----------
    labels_a : ndarray of shape (n_samples,)
    labels_b : ndarray of shape (n_samples,)

    Returns
    -------
    ari : float
    """
    labels_a = np.asarray(labels_a)
    labels_b = np.asarray(labels_b)
    if labels_a.shape != labels_b.shape or labels_a.ndim != 1:
        raise ValueError("labels_a and labels_b must be 1D arrays of the same length.")

    _, a_idx = np.unique(labels_a, return_inverse=True)
    _, b_idx = np.unique(labels_b, return_inverse=True)
    contingency = np.zeros((a_idx.max() + 1, b_idx.max() + 1))
    np.add.at(contingency, (a_idx, b_idx), 1)

    def pairs(counts: np.ndarray) -> float:
        return float(np.sum(counts * (counts - 1) / 2))

    index = pairs(contingency)
    pairs_a = pairs(contingency.sum(axis=1))
    pairs_b = pairs(contingency.sum(axis=0))
    expected = pairs_a * pairs_b / pairs(np.array([labels_a.size]))
    max_index = (pairs_a + pairs_b) / 2
    if max_index == expected:
        return 1.0
    return (index - expected) / (max_index - expected)
