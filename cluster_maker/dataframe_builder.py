###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

from typing import List, Dict, Any, Sequence

import numpy as np
import pandas as pd


def define_dataframe_structure(column_specs: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Define a seed DataFrame describing cluster centres.

    Parameters
    ----------
    column_specs : list of dict
        Each dict must contain:
        - 'name': str    – the column name
        - 'reps': list   – list of centre values, one per cluster

        Example:
        [
            {"name": "x", "reps": [0.0, 5.0, -5.0]},
            {"name": "y", "reps": [0.0, 5.0, -5.0]},
        ]

    Returns
    -------
    seed_df : pandas.DataFrame
        DataFrame with one row per cluster and one column per feature.
    """
    if not column_specs:
        raise ValueError("column_specs must be a non-empty list of dictionaries.")

    # Check consistency of 'reps' lengths
    reps_lengths = [len(spec.get("reps", [])) for spec in column_specs]
    if len(set(reps_lengths)) != 1:
        raise ValueError("All 'reps' lists must have the same length (number of clusters).")

    n_clusters = reps_lengths[0]
    data = {}
    for spec in column_specs:
        name = spec.get("name")
        reps = spec.get("reps")
        if name is None or reps is None:
            raise ValueError("Each column_specs entry must have 'name' and 'reps' keys.")
        if not isinstance(reps, Sequence):
            raise TypeError("'reps' must be a sequence of values.")
        if len(reps) != n_clusters:
            raise ValueError("All 'reps' lists must have the same length.")
        data[name] = list(reps)

    seed_df = pd.DataFrame(data)
    seed_df.index.name = "cluster_id"
    return seed_df


def simulate_data(
    seed_df: pd.DataFrame,
    n_points: int = 100,
    cluster_std: float = 1.0,
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Simulate clustered data around the given cluster centres.

    Parameters
    ----------
    seed_df : pandas.DataFrame
        Rows represent cluster centres, columns represent features.
    n_points : int, default 100
        Total number of data points to simulate.
    cluster_std : float, default 1.0
        Standard deviation of Gaussian noise added around centres.
    random_state : int or None, default None
        Random seed for reproducibility.

    Returns
    -------
    data : pandas.DataFrame
        Simulated data with all original feature columns plus a 'true_cluster'
        column indicating the generating cluster.
    """
    if n_points <= 0:
        raise ValueError("n_points must be a positive integer.")
    if cluster_std <= 0:
        raise ValueError("cluster_std must be positive.")

    rng = np.random.RandomState(random_state)
    centres = seed_df.to_numpy(dtype=float)
    n_clusters, n_features = centres.shape

    # Distribute points as evenly as possible across clusters.
    base = n_points // n_clusters
    remainder = n_points % n_clusters
    counts = np.full(n_clusters, base, dtype=int)
    counts[:remainder] += 1

    records = []
    for cluster_id, (centre, count) in enumerate(zip(centres, counts)):
        noise = rng.normal(loc=0.0, scale=cluster_std, size=(count, n_features))
        points = centre + noise
        for point in points:
            record = {col: val for col, val in zip(seed_df.columns, point)}
            record["true_cluster"] = cluster_id
            records.append(record)

    data = pd.DataFrame.from_records(records)
    return data


def distort_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    spacing_factor: float = 1.0,
    stretch: float = 1.0,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """
    Make a clustered data set harder: move the clusters closer, then stretch it.

    Each cluster is shifted towards the overall centre so that the distances
    between cluster centres are multiplied by spacing_factor, while the spread
    of the points inside each cluster is unchanged. The whole data set is then
    stretched by the factor stretch along the direction angle_deg (first two
    features), so every cluster becomes the same elongated ellipse.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        At least two features.
    labels : ndarray of shape (n_samples,)
        Cluster of each sample.
    spacing_factor : float, default 1.0
        Factor applied to the distances between cluster centres (0 < factor;
        below 1 brings the clusters closer).
    stretch : float, default 1.0
        Stretch factor along angle_deg (at least 1 lengthens the clusters).
    angle_deg : float, default 0.0
        Direction of the stretch in degrees, measured from the first feature.

    Returns
    -------
    X_distorted : ndarray of shape (n_samples, n_features)
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError(f"X must be a 2D array with at least 2 features, got shape {X.shape}.")
    if labels.shape != (X.shape[0],):
        raise ValueError(f"labels must have one entry per row of X, got shape {labels.shape}.")
    if spacing_factor <= 0:
        raise ValueError(f"spacing_factor must be positive, got {spacing_factor}.")
    if stretch <= 0:
        raise ValueError(f"stretch must be positive, got {stretch}.")

    centre = X.mean(axis=0)
    clusters, inverse = np.unique(labels, return_inverse=True)
    cluster_means = np.array([X[labels == c].mean(axis=0) for c in clusters])
    moved = X - (1.0 - spacing_factor) * (cluster_means[inverse] - centre)

    a = np.radians(angle_deg)
    direction = np.zeros(X.shape[1])
    direction[:2] = [np.cos(a), np.sin(a)]
    # Stretch only the component along direction: I + (stretch - 1) d d^T
    stretch_map = np.eye(X.shape[1]) + (stretch - 1.0) * np.outer(direction, direction)
    return centre + (moved - centre) @ stretch_map.T
