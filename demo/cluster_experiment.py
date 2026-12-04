###
## cluster_maker: computational experiment on dispersion and cluster area
## MA52109 Practical - University of Bath
## December 2026
###

"""
Computational experiment investigating how the dispersion of simulated
two-dimensional data affects the area occupied by clusters identified by
K-means.

Data are simulated around three fixed centres with ``dataframe_builder``, for a
range of values of the standard deviation (the dispersion). Each dataset is
partitioned with the ``cluster_maker`` K-means implementation using k = 3, and
the area of each cluster is measured as the area of the convex hull of its
points, computed with ``scipy.spatial.ConvexHull``. For comparison, the same
measurement is made on the true generating groups. Every dispersion level is
repeated with several random seeds, and the mean and standard deviation of the
cluster area are reported.

Figures are saved to the ``demo_output`` directory in the project root.

Usage (from the project root)::

    python demo/cluster_experiment.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
from scipy.spatial import ConvexHull

from cluster_maker.algorithms import kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data


OUTPUT_DIR = Path(__file__).resolve().parent.parent / "demo_output"
N_CLUSTERS = 3
N_POINTS = 300
CENTRE_RADIUS = 5.0
DISPERSIONS = np.linspace(0.25, 3.0, 12)
N_REPEATS = 10
EXAMPLE_DISPERSIONS = (0.5, 1.5, 3.0)


def build_centres():
    """
    Define three cluster centres equally spaced on a circle about the origin.

    Returns
    -------
    seed_df : pandas.DataFrame
        One row per cluster centre, with columns 'x' and 'y'.
    """
    angles = 2 * np.pi * np.arange(N_CLUSTERS) / N_CLUSTERS
    return define_dataframe_structure([
        {"name": "x", "reps": list(CENTRE_RADIUS * np.cos(angles))},
        {"name": "y", "reps": list(CENTRE_RADIUS * np.sin(angles))},
    ])


def mean_hull_area(X, labels):
    """
    Compute the mean convex-hull area of the clusters defined by a labelling.

    In two dimensions, the ``volume`` attribute of ``ConvexHull`` is the
    enclosed area (the ``area`` attribute is the perimeter). Clusters with
    fewer than three points enclose no area and are excluded.

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
        Point coordinates.
    labels : ndarray of shape (n_samples,)
        Cluster label of each point.

    Returns
    -------
    area : float
        Mean convex-hull area over the clusters, or NaN if no cluster has at
        least three points.
    """
    areas = [ConvexHull(X[labels == label]).volume
             for label in np.unique(labels) if np.sum(labels == label) >= 3]
    return float(np.mean(areas)) if areas else float("nan")


def run_experiment(seed_df):
    """
    Measure the mean cluster area at every dispersion level.

    Parameters
    ----------
    seed_df : pandas.DataFrame
        Cluster centres, as returned by ``build_centres``.

    Returns
    -------
    results : dict of str to ndarray
        Arrays of length ``len(DISPERSIONS)`` with keys 'kmeans_mean',
        'kmeans_std', 'true_mean' and 'true_std', giving the mean and standard
        deviation over repetitions of the mean cluster area for the K-means
        clusters and for the true groups.
    """
    kmeans_areas = np.zeros((len(DISPERSIONS), N_REPEATS))
    true_areas = np.zeros((len(DISPERSIONS), N_REPEATS))

    for i, dispersion in enumerate(DISPERSIONS):
        for seed in range(N_REPEATS):
            data = simulate_data(seed_df, n_points=N_POINTS, cluster_std=dispersion,
                                 random_state=seed)
            X = data[["x", "y"]].to_numpy()
            labels, _ = kmeans(X, k=N_CLUSTERS, random_state=seed)
            kmeans_areas[i, seed] = mean_hull_area(X, labels)
            true_areas[i, seed] = mean_hull_area(X, data["true_cluster"].to_numpy())

    return {
        "kmeans_mean": np.nanmean(kmeans_areas, axis=1),
        "kmeans_std": np.nanstd(kmeans_areas, axis=1),
        "true_mean": np.nanmean(true_areas, axis=1),
        "true_std": np.nanstd(true_areas, axis=1),
    }


def loglog_slope(dispersions, areas):
    """
    Estimate the exponent b in the relation area = a * dispersion**b.

    Parameters
    ----------
    dispersions, areas : ndarray
        Corresponding values of dispersion and mean cluster area.

    Returns
    -------
    slope : float
        Least-squares slope of log(area) against log(dispersion).
    """
    return float(np.polyfit(np.log(dispersions), np.log(areas), 1)[0])


def plot_area_against_dispersion(results):
    """
    Plot mean cluster area against dispersion on linear and logarithmic axes.

    Parameters
    ----------
    results : dict of str to ndarray
        Output of ``run_experiment``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure with two panels.
    """
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(12, 5))

    for ax in (ax_lin, ax_log):
        ax.errorbar(DISPERSIONS, results["kmeans_mean"], yerr=results["kmeans_std"],
                    marker="o", capsize=3, label="K-means clusters")
        ax.errorbar(DISPERSIONS, results["true_mean"], yerr=results["true_std"],
                    marker="s", capsize=3, linestyle="--", label="True groups")
        ax.set_xlabel("Dispersion (standard deviation of simulated data)")
        ax.set_ylabel("Mean convex-hull area per cluster")
        ax.grid(True, alpha=0.3)

    reference = 0.5 * results["true_mean"][0] * (DISPERSIONS / DISPERSIONS[0]) ** 2
    ax_log.plot(DISPERSIONS, reference, color="grey", linestyle=":",
                label="Reference slope 2 (area proportional to dispersion squared)")
    ax_log.set_xscale("log")
    ax_log.set_yscale("log")
    ax_log.set_xticks([0.25, 0.5, 1.0, 2.0, 3.0])
    ax_log.xaxis.set_major_formatter(ScalarFormatter())
    ax_log.xaxis.set_minor_formatter(NullFormatter())

    ax_lin.set_title("Cluster area against dispersion")
    ax_log.set_title("Logarithmic axes")
    ax_lin.legend()
    ax_log.legend(loc="upper left", fontsize="small")
    fig.suptitle(f"Mean of {N_REPEATS} repetitions per dispersion level "
                 f"({N_POINTS} points, k = {N_CLUSTERS}); error bars show one standard deviation")
    fig.tight_layout()
    return fig


def plot_examples(seed_df):
    """
    Plot example K-means partitions with their convex hulls at three dispersions.

    Parameters
    ----------
    seed_df : pandas.DataFrame
        Cluster centres, as returned by ``build_centres``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure with one panel per value in ``EXAMPLE_DISPERSIONS``.
    """
    fig, axes = plt.subplots(1, len(EXAMPLE_DISPERSIONS), figsize=(15, 5))
    colours = plt.get_cmap("tab10")

    for ax, dispersion in zip(axes, EXAMPLE_DISPERSIONS):
        data = simulate_data(seed_df, n_points=N_POINTS, cluster_std=dispersion,
                             random_state=0)
        X = data[["x", "y"]].to_numpy()
        labels, centroids = kmeans(X, k=N_CLUSTERS, random_state=0)

        for label in range(N_CLUSTERS):
            points = X[labels == label]
            ax.scatter(points[:, 0], points[:, 1], s=10, color=colours(label), alpha=0.7)
            if len(points) >= 3:
                hull = ConvexHull(points)
                vertices = np.append(hull.vertices, hull.vertices[0])
                ax.plot(points[vertices, 0], points[vertices, 1], color=colours(label))
        ax.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=120,
                   color="black", label="Centroids")

        ax.set_title(f"Dispersion = {dispersion}: mean area = "
                     f"{mean_hull_area(X, labels):.1f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.legend(loc="upper right")

    fig.suptitle("K-means clusters (k = 3) and their convex hulls")
    fig.tight_layout()
    return fig


def main():
    """Run the experiment, print a summary table and save both figures."""
    print("Experiment: effect of data dispersion on the area of K-means clusters")
    print(f"{N_CLUSTERS} clusters, {N_POINTS} points, {N_REPEATS} repetitions "
          f"per dispersion level.\n")

    seed_df = build_centres()
    results = run_experiment(seed_df)

    print(f"{'Dispersion':>10}  {'K-means area':>18}  {'True-group area':>18}")
    for i, dispersion in enumerate(DISPERSIONS):
        print(f"{dispersion:>10.2f}  "
              f"{results['kmeans_mean'][i]:>9.2f} +/- {results['kmeans_std'][i]:<5.2f}  "
              f"{results['true_mean'][i]:>9.2f} +/- {results['true_std'][i]:<5.2f}")

    low = DISPERSIONS <= 1.0
    high = DISPERSIONS >= 2.0
    print("\nFitted exponent b in area = a * dispersion**b:")
    print(f"  dispersion <= 1.0:  K-means {loglog_slope(DISPERSIONS[low], results['kmeans_mean'][low]):.2f}, "
          f"true groups {loglog_slope(DISPERSIONS[low], results['true_mean'][low]):.2f}")
    print(f"  dispersion >= 2.0:  K-means {loglog_slope(DISPERSIONS[high], results['kmeans_mean'][high]):.2f}, "
          f"true groups {loglog_slope(DISPERSIONS[high], results['true_mean'][high]):.2f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for fig, filename in ((plot_area_against_dispersion(results), "experiment_area_vs_dispersion.png"),
                          (plot_examples(seed_df), "experiment_example_hulls.png")):
        fig.savefig(OUTPUT_DIR / filename, dpi=150)
        plt.close(fig)
        print(f"\nFigure saved to {OUTPUT_DIR / filename}")


if __name__ == "__main__":
    main()