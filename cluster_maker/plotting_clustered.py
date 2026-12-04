###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

import os
from typing import Dict, List, Tuple, Optional, Union

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Patch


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
    values = [scores[k] for k in k_values]
    colours = ["tab:orange" if k == best_k else "tab:blue" for k in k_values]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(k_values, values, width=0.7, color=colours)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=2, fontsize=8)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_xticks(k_values)
    ax.set_ylim(0, max(1.0, max(values) * 1.1))
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    if best_k is not None:
        ax.legend(handles=[Patch(color="tab:orange", label=f"best k = {best_k}")])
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


def cluster_colour(cluster_id: int, n_clusters: int) -> tuple:
    """
    Colour of a cluster: entry cluster_id of tab10 (up to 10 clusters) or tab20.

    Using this function everywhere gives cluster i the same colour in every figure.

    Parameters
    ----------
    cluster_id : int
        Cluster index, 0 <= cluster_id < n_clusters.
    n_clusters : int
        Total number of clusters drawn in the figure set.

    Returns
    -------
    colour : RGBA tuple
    """
    if not 0 <= cluster_id < n_clusters:
        raise ValueError(f"cluster_id = {cluster_id} is outside 0..{n_clusters - 1}.")
    cmap = plt.get_cmap("tab10" if n_clusters <= 10 else "tab20")
    return cmap(cluster_id % cmap.N)


def save_figure(fig: plt.Figure, path: str) -> str:
    """
    Save a figure (dpi 150, tight box), close it and return the path.

    Parameters
    ----------
    fig : matplotlib Figure
    path : str
        Output file name; the folder is created if missing.

    Returns
    -------
    path : str
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _hex_handle(label: str) -> Line2D:
    """Legend handle for the black-edged hexagon that marks cluster centres."""
    return Line2D([0], [0], marker="h", linestyle="", markersize=12,
                  markerfacecolor="lightgrey", markeredgecolor="black", label=label)


def _dot_handle(colour: tuple, label: str) -> Line2D:
    """Legend handle for the points of one cluster."""
    return Line2D([0], [0], marker="o", linestyle="", markersize=7, color=colour, label=label)


def _two_std_ellipse(centre, covariance, colour, **style) -> Ellipse:
    """Unfilled ellipse covering 2 standard deviations of a Gaussian blob."""
    vals, vecs = np.linalg.eigh(np.asarray(covariance, dtype=float))
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))      # major axis direction
    w, h = 4.0 * np.sqrt(np.maximum(vals[::-1], 0.0))
    return Ellipse(tuple(centre), w, h, angle=angle, fill=False, edgecolor=colour, **style)


def _pack_columns(axes: np.ndarray) -> None:
    """Move equal-aspect panels towards each other, removing the gap between columns."""
    n_cols = axes.shape[1]
    for j in range(n_cols):
        for ax in axes[:, j]:
            ax.set_anchor("E" if j == 0 else "W" if j == n_cols - 1 else "C")


def _place_arrow_label(ax, text, centre, d, length, points) -> None:
    """Write text just beside the arrow, parallel to it, on the spot that covers fewest points."""
    fig = ax.figure
    fig.canvas.draw()
    angle = np.degrees(np.arctan2(d[1], d[0]))
    style = dict(textcoords="offset points", ha="center", rotation_mode="anchor", fontsize=9,
                 zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    probe = ax.annotate(text, xy=centre, xytext=(0, 0), va="bottom", rotation=0, **style)
    box = probe.get_window_extent(fig.canvas.get_renderer())
    probe.remove()
    pix, scale = ax.transData.transform(points), fig.dpi / 72.0
    perp = np.array([-d[1], d[0]])
    best = None
    for t in np.arange(-0.4, 0.41, 0.1):
        for sign in (1, -1):
            anchor = ax.transData.transform(centre + t * length * d) + sign * 4 * scale * perp
            rel = pix - (anchor + sign * 0.5 * box.height * perp)    # from the middle of the text
            inside = ((np.abs(rel @ d) < box.width / 2 + 5)
                      & (np.abs(rel @ perp) < box.height / 2 + 5))
            if best is None or inside.sum() < best[0]:
                best = (int(inside.sum()), t, sign)
    _, t, sign = best
    ax.annotate(text, xy=centre + t * length * d, xytext=sign * 4 * perp,
                va="bottom" if sign > 0 else "top", rotation=angle, **style)


def _legend_layout(fig: plt.Figure, handles: list, ncol: int, fontsize: float = 10) -> None:
    """Shared legend at the bottom with room reserved below the panels."""
    rows = -(-len(handles) // ncol)
    fig.legend(handles=handles, loc="lower center", ncol=ncol, fontsize=fontsize)
    fig.tight_layout(rect=(0, 0.035 + 0.035 * rows, 1, 0.95))


def plot_stretch_view(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    covariance: np.ndarray,
    whitened: np.ndarray,
    stretch: float,
    angle_deg: float,
    xlabel: str = "X1",
    ylabel: str = "X2",
    title: Optional[str] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Raw data and the same data after undoing a linear stretch, side by side.

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
        Raw data.
    labels : ndarray of shape (n_samples,)
        Cluster ids 0..k-1.
    centroids : ndarray of shape (k, 2)
        Cluster means in raw coordinates.
    covariance : ndarray of shape (2, 2)
        Shared blob covariance in raw coordinates.
    whitened : ndarray of shape (n_samples, 2)
        De-stretched, centred data (blob standard deviation 1 in every direction).
    stretch : float
        Stretch factor along the stretch direction.
    angle_deg : float
        Direction of the stretch in the raw data, degrees from the first axis.
    xlabel, ylabel : str
        Raw axis labels.
    title : str or None
        Figure title.

    Returns
    -------
    fig, axes : matplotlib Figure and array of the two Axes
    """
    X, lab = np.asarray(X, dtype=float), np.asarray(labels).astype(int)
    W, cen = np.asarray(whitened, dtype=float), np.asarray(centroids, dtype=float)
    k = max(len(cen), int(lab.max()) + 1)
    counts = np.bincount(lab, minlength=k)
    s, alpha = (8.0, 0.7) if len(X) > 500 else (25.0, 0.9)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for c in range(k):
        colour = cluster_colour(c, k)
        m = lab == c
        axes[0].scatter(X[m, 0], X[m, 1], s=s, alpha=alpha, color=colour)
        axes[1].scatter(W[m, 0], W[m, 1], s=s, alpha=alpha, color=colour)
        axes[0].add_patch(_two_std_ellipse(cen[c], covariance, colour, linewidth=1.5))
        wmean = W[m].mean(axis=0)
        axes[1].add_patch(Circle(tuple(wmean), 2.0, fill=False, edgecolor=colour, linewidth=1.5))
        for ax, pt in ((axes[0], cen[c]), (axes[1], wmean)):
            ax.scatter(pt[0], pt[1], marker="h", s=160, color=colour, edgecolor="black",
                       linewidths=1.5, zorder=3)
    # Arrow through the data centre along the stretch direction.
    centre = X.mean(axis=0)
    span = float(np.ptp(X, axis=0).max())
    d = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    tail, head = centre - 0.2 * span * d, centre + 0.2 * span * d
    axes[0].annotate("", xy=head, xytext=tail,
                     arrowprops=dict(arrowstyle="-|>", lw=3, color="black", mutation_scale=22),
                     zorder=4)
    axes[0].set(xlabel=xlabel, ylabel=ylabel, title="Raw data (as in the file)")
    axes[1].set(xlabel="De-stretched axis 1 (blob std units)",
                ylabel="De-stretched axis 2 (blob std units)", title="After undoing the stretch")
    for ax in axes:
        ax.set_aspect("equal")
        ax.autoscale_view()
    _pack_columns(axes.reshape(1, 2))
    handles = [_dot_handle(cluster_colour(c, k), f"Cluster {c} (n={counts[c]})") for c in range(k)]
    handles += [_hex_handle("Centres"),
                Line2D([0], [0], color="dimgrey", linewidth=1.5, label="2-std blob outline")]
    if title:
        fig.suptitle(title, fontsize=13)
    _legend_layout(fig, handles, ncol=7 if k > 8 else len(handles))
    _place_arrow_label(axes[0], f"stretch {stretch:.2f}x along {angle_deg:.0f}°", centre, d,
                       0.4 * span, np.vstack([X, cen]))
    return fig, axes


def plot_methods_grid(
    X: np.ndarray,
    panels: Dict[str, Union[None, Tuple[np.ndarray, Optional[np.ndarray]]]],
    suptitle: str,
    xlabel: str = "X1",
    ylabel: str = "X2",
    outline: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    The same data under 2 to 4 clusterings, one equal-aspect panel each.

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
    panels : dict
        Panel title -> None (raw data in grey) or (labels, centroids) with
        centroids an ndarray of shape (k, 2) or None. Two, three or four entries.
    suptitle : str
        Figure title.
    xlabel, ylabel : str
        Axis labels.
    outline : (centres, covariance) or None
        If given, 2-std ellipses (grey, dashed) are drawn on the raw panels.

    Returns
    -------
    fig, axes : matplotlib Figure and flat array of Axes
    """
    if len(panels) not in (2, 3, 4):
        raise ValueError(f"panels must have 2, 3 or 4 entries; got {len(panels)}.")
    X = np.asarray(X, dtype=float)
    n = max([int(np.max(c[0])) + 1 for c in panels.values() if c is not None] or [0])
    s, alpha = (8.0, 0.7) if len(X) > 500 else (25.0, 0.9)
    shape, size = ((2, 2), (12, 11)) if len(panels) == 4 else ((1, len(panels)), (4 * len(panels) + 4, 5))
    fig, axes = plt.subplots(*shape, figsize=size, squeeze=False)
    flat = axes.ravel()
    for ax, (name, content) in zip(flat, panels.items()):
        if content is None:
            ax.scatter(X[:, 0], X[:, 1], s=s, alpha=alpha, color="tab:gray")
            if outline is not None:
                for c in np.asarray(outline[0], dtype=float):
                    ax.add_patch(_two_std_ellipse(c, outline[1], "black", linewidth=1.2,
                                                  linestyle="--"))
        else:
            lab, cen = np.asarray(content[0]).astype(int), content[1]
            for c in np.unique(lab):
                ax.scatter(X[lab == c, 0], X[lab == c, 1], s=s, alpha=alpha,
                           color=cluster_colour(int(c), n))
            if cen is not None:
                for i, pt in enumerate(np.asarray(cen, dtype=float)):
                    ax.scatter(pt[0], pt[1], marker="h", s=160, edgecolor="black", linewidths=1.5,
                               color=cluster_colour(i, n) if i < n else "lightgrey", zorder=3)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_title(name, fontsize=11)
        ax.set_aspect("equal")
        ax.autoscale_view()
    _pack_columns(axes)
    handles = [_dot_handle(cluster_colour(i, n), f"Cluster {i}") for i in range(n)]
    handles.append(_hex_handle("Centres"))
    if outline is not None:
        handles.append(Line2D([0], [0], color="black", linestyle="--", label="2-std blob outline"))
    fig.suptitle(suptitle, fontsize=13)
    _legend_layout(fig, handles, ncol=min(len(handles), 8), fontsize=8)
    return fig, flat


def plot_ari_by_method(
    variant_names: List[str],
    ari_by_method: Dict[str, List[float]],
    threshold: float = 0.95,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Grouped bars of the adjusted Rand index: one group per data variant, one bar per method.

    Parameters
    ----------
    variant_names : list of str
        One x group per data variant.
    ari_by_method : dict
        Method name -> list with one ARI per variant.
    threshold : float, default 0.95
        Dashed reference line.
    title : str or None

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    m, v = len(ari_by_method), len(variant_names)
    palette = ["tab:blue", "tab:green", "tab:orange", "tab:red", "tab:purple", "tab:brown"]
    width = 0.8 / max(m, 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    for j, (method, values) in enumerate(ari_by_method.items()):
        if len(values) != v:
            raise ValueError(f"{method!r} has {len(values)} values for {v} variants.")
        bars = ax.bar(np.arange(v) + (j - (m - 1) / 2) * width, values, width=width * 0.95,
                      color=palette[j % len(palette)], label=method)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    ax.axhline(threshold, linestyle="--", color="grey", linewidth=1.5, label=f"ARI = {threshold}")
    ax.set(xticks=np.arange(v), xticklabels=variant_names, ylim=(0, 1.1),
           ylabel="ARI against the true 12 blobs", title=title or "")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    return fig, ax
