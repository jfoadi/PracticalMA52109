###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Union

import numpy as np
import matplotlib.pyplot as plt


def _cluster_cmap(labels: np.ndarray) -> str:
    """
    Qualitative colour map with enough distinct colours for the clusters.
    """
    return "tab10" if len(np.unique(labels)) <= 10 else "tab20"


def plot_clusters_2d(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot clustered data in 2D using the first two features.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features) or None
    title : str or None

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if X.shape[1] < 2:
        raise ValueError("X must have at least 2 features for a 2D plot.")

    fig, ax = plt.subplots()
    scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap=_cluster_cmap(labels), alpha=0.9)

    if centroids is not None:
        # Get the colormap used for clusters
        cmap = plt.get_cmap("tab10")
        # Plot each centroid with the color of its cluster
        for i in range(len(centroids)):
            ax.scatter(
                centroids[i, 0],
                centroids[i, 1],
                marker="h",
                s=200,
                linewidths=2,
                c=[i],                    # <- use same “c” as labels
                cmap=scatter.cmap,        # <- same colormap
                norm=scatter.norm,        # <- same normalisation
                edgecolor="black",
                label="Centroids" if i == 0 else "",
            )
        ax.legend()

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    if title:
        ax.set_title(title)

    fig.colorbar(scatter, ax=ax, label="Cluster label")
    fig.tight_layout()
    return fig, ax


def plot_elbow(
    k_values: List[int],
    inertias: List[float],
    title: str = "Elbow Curve",
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot inertia vs k (elbow method).

    Parameters
    ----------
    k_values : list of int
    inertias : list of float
    title : str, default "Elbow Curve"

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if len(k_values) != len(inertias):
        raise ValueError("k_values and inertias must have the same length.")

    fig, ax = plt.subplots()
    ax.plot(k_values, inertias, marker="o")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    return fig, ax


def plot_silhouette_by_k(
    scores: Dict[int, float],
    best_k: Optional[int] = None,
    title: str = "Silhouette score by number of clusters",
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Bar chart of silhouette score against the number of clusters.

    Parameters
    ----------
    scores : dict
        Mapping from k to silhouette score, as returned by select_k_silhouette.
    best_k : int or None
        If given, this bar is highlighted and labelled.
    title : str

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    k_values = sorted(scores)
    colours = ["tab:orange" if k == best_k else "tab:blue" for k in k_values]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(k_values, [scores[k] for k in k_values], color=colours)
    if best_k is not None:
        ax.annotate(f"k = {best_k}\n{scores[best_k]:.3f}", (best_k, scores[best_k]),
                    ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_xticks(k_values)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def plot_cluster_comparison(
    X: np.ndarray,
    panels: Dict[str, Union[Optional[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]]],
    title: Optional[str] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Side-by-side 2D scatter plots of the same data under different clusterings.

    Each panel has an equal scale on both axes, so shapes are not distorted.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Only the first two features are plotted.
    panels : dict
        Mapping from panel title to labels (ndarray of shape (n_samples,)), or
        to None for the unclustered data. A (data, labels) pair plots other
        coordinates of the same samples in that panel, e.g. transformed data.
    title : str or None
        Figure title.

    Returns
    -------
    fig : matplotlib Figure
    axes : ndarray of matplotlib Axes
    """
    if X.shape[1] < 2:
        raise ValueError("X must have at least 2 features for a 2D plot.")
    if not panels:
        raise ValueError("panels must contain at least one entry.")

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.4), squeeze=False)
    for ax, (panel_title, content) in zip(axes[0], panels.items()):
        data, labels = content if isinstance(content, tuple) else (X, content)
        if labels is None:
            ax.scatter(data[:, 0], data[:, 1], s=8, color="grey")
        else:
            ax.scatter(data[:, 0], data[:, 1], c=labels, s=8, cmap=_cluster_cmap(labels))
        ax.set_title(panel_title, fontsize=10)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.set_aspect("equal")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axes[0]
