###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.cluster import KMeans

DEFAULT_MAX_K = 30
MAX_AFFINITY_SAMPLES = 5000
DESTRETCH_METHODS = ("affinity_propagation", "auto_kmeans")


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


# ----------------------------------------------------------------------------
# Clustering of points arranged in regular patterns (lattices of blobs)
#
# The functions below need no number of clusters from the user and do not
# depend on a lucky random start. They use NumPy only, and return
# (labels, centroids) like kmeans and sklearn_kmeans, so they work unchanged
# with the evaluation, plotting and interface modules.
# ----------------------------------------------------------------------------


def _validate_data(X: np.ndarray) -> np.ndarray:
    """
    Check that X is a non-empty, finite 2D NumPy array and return it as floats.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(
            f"X must be a non-empty 2D array of shape (n_samples, n_features), got shape {X.shape}."
        )
    X = X.astype(float)
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains missing or infinite values.")
    return X


def _validate_k(k: int, n_samples: int) -> None:
    """
    Check that k is an integer between 1 and the number of samples.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be an integer, got {k!r}.")
    if not 1 <= k <= n_samples:
        raise ValueError(f"k must be between 1 and the number of samples ({n_samples}), got {k}.")


def _pairwise_sq_distances(X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Squared Euclidean distances between the rows of X and the rows of Y.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    Y : ndarray of shape (m_samples, n_features) or None
        If None, distances between the rows of X are returned.

    Returns
    -------
    distances : ndarray of shape (n_samples, m_samples)
    """
    Y = X if Y is None else Y
    sq = (
        np.sum(X ** 2, axis=1)[:, np.newaxis]
        + np.sum(Y ** 2, axis=1)[np.newaxis, :]
        - 2.0 * X @ Y.T
    )
    return np.maximum(sq, 0.0)  # remove tiny negative values from rounding


def _relabel_by_position(labels: np.ndarray, centroids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Renumber clusters by centroid position (first feature, then second).

    The partition is unchanged; only the numbering is made reproducible, so
    two runs that find the same clusters also give them the same labels.
    """
    order = np.lexsort(centroids[:, ::-1].T)
    new_label = np.empty_like(order)
    new_label[order] = np.arange(len(order))
    return new_label[labels], centroids[order]


def init_centroids_plusplus(
    X: np.ndarray,
    k: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Choose k initial centroids from X with the k-means++ rule.

    The first centroid is a random sample. Each further centroid is drawn with
    probability proportional to the squared distance from the nearest centroid
    already chosen, so the starting centroids are spread over the whole data
    set instead of several of them landing in the same blob.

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
    X = _validate_data(X)
    n_samples = X.shape[0]
    _validate_k(k, n_samples)

    rng = np.random.RandomState(random_state)
    centroids = np.empty((k, X.shape[1]), dtype=float)
    centroids[0] = X[rng.randint(n_samples)]
    closest_sq = _pairwise_sq_distances(X, centroids[:1]).ravel()

    for i in range(1, k):
        total = closest_sq.sum()
        if total > 0:
            idx = rng.choice(n_samples, p=closest_sq / total)
        else:
            # Every point coincides with a chosen centroid (duplicated data)
            idx = rng.randint(n_samples)
        centroids[i] = X[idx]
        closest_sq = np.minimum(closest_sq, _pairwise_sq_distances(X, centroids[i:i + 1]).ravel())

    return centroids


def robust_kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    K-means with k-means++ initialisation and several restarts.

    Runs the same assignment and update steps as kmeans, from n_init
    k-means++ starts, and keeps the solution with the lowest inertia. This
    avoids the poor local minima (two blobs merged, another split) that a
    single random start often reaches when there are many clusters.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k : int
        Number of clusters.
    n_init : int, default 10
        Number of k-means++ starts.
    max_iter : int, default 300
        Maximum number of iterations per start.
    tol : float, default 1e-4
        Convergence tolerance on centroid movement.
    random_state : int or None

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
        Clusters are numbered by centroid position.
    """
    X = _validate_data(X)
    _validate_k(k, X.shape[0])
    if isinstance(n_init, bool) or not isinstance(n_init, (int, np.integer)) or n_init < 1:
        raise ValueError(f"n_init must be a positive integer, got {n_init!r}.")

    rng = np.random.RandomState(random_state)
    seeds = rng.randint(0, 2 ** 31 - 1, size=n_init)
    best_inertia = np.inf
    best_labels, best_centroids = None, None

    for seed in seeds:
        centroids = init_centroids_plusplus(X, k, random_state=seed)
        for _ in range(max_iter):
            labels = assign_clusters(X, centroids)
            new_centroids = update_centroids(X, labels, k, random_state=seed)
            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            if shift < tol:
                break
        labels = assign_clusters(X, centroids)
        # Same quantity as evaluation.compute_inertia (not imported: evaluation imports this module)
        inertia = float(np.sum((X - centroids[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia, best_labels, best_centroids = inertia, labels, centroids

    return _relabel_by_position(best_labels, best_centroids)


def _silhouette_numpy(
    X: np.ndarray,
    labels: np.ndarray,
    max_samples: int = 2000,
    random_state: Optional[int] = None,
) -> float:
    """
    Mean silhouette coefficient, computed with NumPy.

    For data sets larger than max_samples, the score is computed on a random
    subsample of that size so memory use stays bounded.

    Returns
    -------
    score : float
        Between -1 and 1; higher means compact, well separated clusters.
    """
    n_samples = X.shape[0]
    if n_samples > max_samples:
        idx = np.random.RandomState(random_state).choice(n_samples, size=max_samples, replace=False)
        X, labels = X[idx], labels[idx]

    clusters, inverse = np.unique(labels, return_inverse=True)
    if len(clusters) < 2:
        raise ValueError("Silhouette score requires at least 2 clusters.")

    distances = np.sqrt(_pairwise_sq_distances(X))
    one_hot = np.eye(len(clusters))[inverse]
    sizes = one_hot.sum(axis=0)
    sum_to_cluster = distances @ one_hot  # (n, n_clusters)

    rows = np.arange(X.shape[0])
    own_size = sizes[inverse]
    a = sum_to_cluster[rows, inverse] / np.maximum(own_size - 1, 1)
    mean_to_cluster = sum_to_cluster / sizes
    mean_to_cluster[rows, inverse] = np.inf
    b = mean_to_cluster.min(axis=1)

    s = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    s[own_size == 1] = 0.0  # silhouette convention for single-point clusters
    return float(s.mean())


def select_k_silhouette(
    X: np.ndarray,
    k_values: Optional[Sequence[int]] = None,
    n_init: int = 10,
    random_state: Optional[int] = None,
) -> Dict[int, float]:
    """
    Silhouette score of robust_kmeans for each candidate number of clusters.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k_values : sequence of int or None
        Candidate numbers of clusters, each at least 2. Defaults to
        2..min(DEFAULT_MAX_K, n_samples - 1).
    n_init : int, default 10
        Number of k-means++ starts for each k.
    random_state : int or None

    Returns
    -------
    scores : dict
        Mapping from k to silhouette score. The best k is the one with the
        highest score.
    """
    X = _validate_data(X)
    n_samples = X.shape[0]
    if n_samples < 3:
        raise ValueError(f"At least 3 samples are needed to choose k, got {n_samples}.")
    if k_values is None:
        k_values = range(2, min(DEFAULT_MAX_K, n_samples - 1) + 1)
    k_values = list(k_values)
    if not k_values:
        raise ValueError("k_values must contain at least one value.")
    for k in k_values:
        _validate_k(k, n_samples - 1)
        if k < 2:
            raise ValueError(f"Every k must be at least 2 for the silhouette score, got {k}.")

    scores: Dict[int, float] = {}
    for k in k_values:
        labels, _ = robust_kmeans(X, k, n_init=n_init, random_state=random_state)
        scores[int(k)] = _silhouette_numpy(X, labels, random_state=random_state)
    return scores


def auto_kmeans(
    X: np.ndarray,
    k_values: Optional[Sequence[int]] = None,
    n_init: int = 10,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    K-means that chooses the number of clusters itself.

    Runs robust_kmeans for every candidate k and keeps the k with the highest
    silhouette score (the smallest such k on a tie). Suited to data made of
    compact, similar-sized groups, such as blobs placed on a regular grid.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k_values : sequence of int or None
        Candidate numbers of clusters; see select_k_silhouette.
    n_init : int, default 10
        Number of k-means++ starts for each k.
    random_state : int or None

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
        k is the chosen number of clusters, len(centroids).
    """
    scores = select_k_silhouette(X, k_values=k_values, n_init=n_init, random_state=random_state)
    best_k = max(scores, key=lambda k: (scores[k], -k))
    return robust_kmeans(X, best_k, n_init=n_init, random_state=random_state)


def affinity_propagation(
    X: np.ndarray,
    preference: Optional[float] = None,
    damping: float = 0.9,
    max_iter: int = 500,
    convergence_iter: int = 30,
    random_state: Optional[int] = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Affinity propagation clustering (Frey and Dueck, 2007), with NumPy.

    Every point is a candidate "exemplar" (cluster centre). Points exchange
    two kinds of message until the exemplars stop changing:

    - responsibility r(i, k): how well suited point k is to be the exemplar
      of point i, compared with the other candidates for i;
    - availability a(i, k): how appropriate it is for i to choose k, given
      how many other points also support k.

    The number of clusters is not given: it follows from the data and from
    the preference, the self-similarity of each point. Similarity is the
    negative squared Euclidean distance.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    preference : float or None
        Self-similarity. None uses the median similarity between points, which
        suits groups of similar size. Lower (more negative) values give fewer
        clusters; higher values give more.
    damping : float, default 0.9
        Weight of the previous message, between 0.5 and 1, to avoid oscillation.
    max_iter : int, default 500
        Maximum number of message-passing iterations.
    convergence_iter : int, default 30
        Stop when the set of exemplars has not changed for this many iterations.
    random_state : int or None, default 0
        Seed for the tiny noise that breaks ties between equal similarities.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (n_clusters, n_features)
        Mean of each cluster, numbered by position.

    Raises
    ------
    ValueError
        If the input is invalid, too large for the n_samples x n_samples
        message matrices, or no exemplar emerges.
    """
    X = _validate_data(X)
    n_samples = X.shape[0]
    if n_samples > MAX_AFFINITY_SAMPLES:
        raise ValueError(
            f"affinity_propagation stores {n_samples} x {n_samples} matrices; use at most "
            f"{MAX_AFFINITY_SAMPLES} samples (got {n_samples}) or use auto_kmeans."
        )
    if not 0.5 <= damping < 1:
        raise ValueError(f"damping must be in [0.5, 1), got {damping}.")
    if preference is not None and not np.isfinite(preference):
        raise ValueError(f"preference must be a finite number, got {preference}.")
    if n_samples == 1:
        return np.zeros(1, dtype=int), X.copy()

    S = -_pairwise_sq_distances(X)
    off_diagonal = ~np.eye(n_samples, dtype=bool)
    if preference is None:
        preference = float(np.median(S[off_diagonal]))
    S[np.diag_indices(n_samples)] = preference
    rng = np.random.RandomState(random_state)
    scale = np.abs(S).max() or 1.0
    S += 1e-12 * scale * rng.standard_normal(S.shape)

    rows = np.arange(n_samples)
    R = np.zeros_like(S)
    A = np.zeros_like(S)
    exemplars = np.array([], dtype=int)
    unchanged = 0
    converged = False

    for _ in range(max_iter):
        # Responsibility: s(i,k) minus the best competing a(i,k') + s(i,k')
        AS = A + S
        best = AS.argmax(axis=1)
        first = AS[rows, best]
        AS[rows, best] = -np.inf
        second = AS.max(axis=1)
        R_new = S - first[:, np.newaxis]
        R_new[rows, best] = S[rows, best] - second
        R = damping * R + (1 - damping) * R_new

        # Availability: self-responsibility plus positive support from other points
        R_pos = np.maximum(R, 0)
        R_pos[rows, rows] = R[rows, rows]
        A_new = R_pos.sum(axis=0)[np.newaxis, :] - R_pos
        self_availability = A_new[rows, rows].copy()
        A_new = np.minimum(A_new, 0)
        A_new[rows, rows] = self_availability
        A = damping * A + (1 - damping) * A_new

        new_exemplars = np.flatnonzero(np.diag(A) + np.diag(R) > 0)
        if len(new_exemplars) > 0 and np.array_equal(new_exemplars, exemplars):
            unchanged += 1
            if unchanged >= convergence_iter:
                converged = True
                break
        else:
            unchanged = 0
        exemplars = new_exemplars

    if len(exemplars) == 0:
        raise ValueError(
            "Affinity propagation found no exemplar; try a higher damping, more iterations "
            "or a higher preference."
        )
    if not converged:
        warnings.warn(
            f"Affinity propagation did not converge in {max_iter} iterations; "
            "the result may be unstable.",
            RuntimeWarning,
        )

    labels = np.argmax(S[:, exemplars], axis=1)
    labels[exemplars] = np.arange(len(exemplars))
    centroids = np.array([X[labels == c].mean(axis=0) for c in range(len(exemplars))])
    return _relabel_by_position(labels, centroids)


def _within_cluster_whitener(X: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """
    Linear map that makes the average cluster shape round.

    Pools the within-cluster covariance over every cluster with more than two
    points and returns its inverse square root, so that (X - X.mean(axis=0)) @
    transform has clusters with equal spread in every direction.

    Returns
    -------
    transform : ndarray of shape (n_features, n_features)
    stretch : float
        Ratio of the largest to the smallest within-cluster standard deviation.
    angle_deg : float
        Direction of the largest spread (first two features), in degrees in [0, 180).
    """
    clusters = [c for c in np.unique(labels) if np.sum(labels == c) > 2]
    if not clusters:
        raise ValueError("Cannot estimate the cluster shape: no cluster has more than 2 points.")
    scatter = sum(np.cov(X[labels == c].T) * (np.sum(labels == c) - 1) for c in clusters)
    covariance = scatter / sum(np.sum(labels == c) - 1 for c in clusters)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 1e-12 * eigenvalues.max())
    transform = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    stretch = float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))
    angle_deg = float(np.degrees(np.arctan2(eigenvectors[1, -1], eigenvectors[0, -1])) % 180)
    return transform, stretch, angle_deg


def destretch_clustering(
    X: np.ndarray,
    method: str = "affinity_propagation",
    max_rounds: int = 15,
    tol: float = 0.02,
    random_state: Optional[int] = 0,
    return_info: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
    """
    Cluster a regular pattern that has been stretched by a linear transformation.

    When every cluster is the same ellipse (for example a grid of round blobs
    that has been stretched and rotated), clustering on the raw coordinates can
    merge blobs along the stretched direction. This function estimates the
    shared cluster shape, undoes it, and clusters the corrected data:

    1. affinity_propagation on the raw data gives a first, possibly over-split,
       clustering whose pieces still lie inside single blobs;
    2. the pooled within-cluster covariance gives a linear map that makes the
       clusters round; affinity_propagation is re-run on the mapped data;
    3. step 2 repeats until the estimated stretch changes by less than tol;
    4. the chosen method clusters the corrected data.

    Without distortion the map is close to a rotation and scaling, so the
    result matches the chosen method on the raw data.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        At least two features.
    method : {"affinity_propagation", "auto_kmeans"}, default "affinity_propagation"
        Algorithm used for the final clustering of the corrected data.
    max_rounds : int, default 15
        Maximum number of shape-estimation rounds.
    tol : float, default 0.02
        Stop when the relative change in the estimated stretch is below tol.
    random_state : int or None, default 0
    return_info : bool, default False
        If True, also return a dict with "stretch", "angle_deg" (direction of
        the stretch in the original data), "covariance" (the shared cluster
        covariance in the original coordinates), "rounds" and "whitened" (the
        corrected data, centred).

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (n_clusters, n_features)
        Cluster means in the original coordinates.
    info : dict
        Only if return_info is True.
    """
    X = _validate_data(X)
    if X.shape[1] < 2:
        raise ValueError(f"X must have at least 2 features, got {X.shape[1]}.")
    if method not in DESTRETCH_METHODS:
        raise ValueError(f"Unknown method '{method}'. Use one of: {', '.join(DESTRETCH_METHODS)}.")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, (int, np.integer)) or max_rounds < 1:
        raise ValueError(f"max_rounds must be a positive integer, got {max_rounds!r}.")

    centred = X - X.mean(axis=0)
    labels, _ = affinity_propagation(X, random_state=random_state)
    transform, stretch, angle_deg = _within_cluster_whitener(X, labels)
    rounds = 1
    while rounds < max_rounds:
        labels, _ = affinity_propagation(centred @ transform, random_state=random_state)
        new_transform, new_stretch, new_angle = _within_cluster_whitener(X, labels)
        rounds += 1
        converged = abs(new_stretch - stretch) / stretch < tol
        transform, stretch, angle_deg = new_transform, new_stretch, new_angle
        if converged:
            break
    else:
        if max_rounds > 1:
            warnings.warn(
                f"The cluster shape estimate did not settle in {max_rounds} rounds; "
                "the result may be unreliable.",
                RuntimeWarning,
            )

    whitened = centred @ transform
    if method == "auto_kmeans":
        labels, _ = auto_kmeans(whitened, random_state=random_state)
    else:
        labels, _ = affinity_propagation(whitened, random_state=random_state)
    n_clusters = labels.max() + 1
    centroids = np.array([X[labels == c].mean(axis=0) for c in range(n_clusters)])

    if return_info:
        covariance = np.linalg.inv(transform @ transform)
        info = {"stretch": stretch, "angle_deg": angle_deg, "covariance": covariance,
                "rounds": rounds, "whitened": whitened}
        return labels, centroids, info
    return labels, centroids
