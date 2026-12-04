"""
Experiment: how does the dispersion of simulated 2D data affect the area
occupied by the clusters that K-means finds?

Run from the project root:
    python demo/cluster_experiment.py

Three groups of points are simulated around fixed centres with
cluster_maker's dataframe_builder, for a range of spreads (standard
deviations). Each dataset is clustered with cluster_maker's K-means, and the
area of every cluster is measured as the area of its convex hull
(scipy.spatial.ConvexHull). The hull areas of the true groups are measured
as a control. Each spread is repeated with several random seeds.

Results are printed as a table and saved as plots in
demo_output/cluster_experiment/.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
from scipy.spatial import ConvexHull, QhullError

from cluster_maker import (
    define_dataframe_structure,
    simulate_data,
    kmeans,
    cluster_agreement,
)

# Three centres on an equilateral triangle with side 8
CENTRES_X = [0.0, 8.0, 4.0]
CENTRES_Y = [0.0, 0.0, 4.0 * np.sqrt(3)]
N_CLUSTERS = len(CENTRES_X)
POINTS_PER_CLUSTER = 100
SPREADS = np.arange(0.25, 3.01, 0.25)
N_REPEATS = 20
EXAMPLE_SPREADS = [0.5, 1.5, 3.0]
OUTPUT_DIR = os.path.join("demo_output", "cluster_experiment")


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------

def make_seed_df():
    """Return the cluster-centre table used by every simulation."""
    return define_dataframe_structure([
        {"name": "x", "reps": CENTRES_X},
        {"name": "y", "reps": CENTRES_Y},
    ])


def hull_area(points):
    """
    Area of the convex hull of 2D points.

    Returns 0.0 for fewer than three points or collinear points, where no
    hull with positive area exists.
    """
    if len(points) < 3:
        return 0.0
    try:
        # In 2D, ConvexHull.volume is the area (.area is the perimeter)
        return ConvexHull(points).volume
    except QhullError:
        return 0.0


def simulate_and_cluster(seed_df, spread, seed):
    """
    Simulate one dataset and cluster it with K-means.

    Returns
    -------
    X : ndarray of shape (n_samples, 2)
    labels : ndarray of K-means cluster labels
    true_labels : ndarray of the groups the points were generated from
    """
    data = simulate_data(seed_df, n_points=N_CLUSTERS * POINTS_PER_CLUSTER,
                         cluster_std=spread, random_state=seed)
    X = data[["x", "y"]].to_numpy()
    labels, _ = kmeans(X, k=N_CLUSTERS, random_state=seed)
    return X, labels, data["true_cluster"].to_numpy()


def mean_cluster_area(X, labels):
    """Mean convex hull area over the clusters given by labels."""
    return np.mean([hull_area(X[labels == c]) for c in np.unique(labels)])


def run_experiment(seed_df):
    """
    Run every (spread, seed) combination.

    Returns
    -------
    results : pandas.DataFrame
        One row per run, with the mean K-means cluster area, the mean true
        group area, the hull area of the whole dataset and the agreement
        between K-means clusters and true groups.
    """
    rows = []
    for spread in SPREADS:
        for seed in range(N_REPEATS):
            X, labels, true_labels = simulate_and_cluster(seed_df, spread,
                                                          seed)
            rows.append({
                "spread": spread,
                "kmeans_area": mean_cluster_area(X, labels),
                "true_area": mean_cluster_area(X, true_labels),
                "data_area": hull_area(X),
                "agreement": cluster_agreement(labels, true_labels),
            })
    return pd.DataFrame(rows)


def summarise(results):
    """Mean and standard deviation of each measurement for every spread."""
    return results.groupby("spread").agg(["mean", "std"])


def power_law_exponent(spreads, areas):
    """Slope p of log(area) against log(spread), so area ~ spread**p."""
    slope, _ = np.polyfit(np.log(spreads), np.log(areas), 1)
    return slope


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------

def print_summary(summary, exponents):
    """Print the results table and the fitted growth exponents."""
    table = pd.DataFrame({
        "K-means area": summary[("kmeans_area", "mean")],
        "(std)": summary[("kmeans_area", "std")],
        "True-group area": summary[("true_area", "mean")],
        "(std) ": summary[("true_area", "std")],
        "Whole data / 3": summary[("data_area", "mean")] / N_CLUSTERS,
        "Agreement %": 100 * summary[("agreement", "mean")],
    })
    print(f"\nMean convex hull area per cluster "
          f"({N_REPEATS} repeats per spread)\n")
    print(table.round(2).to_string())
    print("\nFitted growth (area ~ spread^p):")
    for name, p in exponents.items():
        print(f"  {name}: p = {p:.2f}")


def plot_area_vs_spread(summary, path):
    """Plot mean cluster area against spread on linear and log-log axes."""
    spreads = summary.index.to_numpy()
    series = [
        ("kmeans_area", "K-means clusters", "tab:blue"),
        ("true_area", "True groups (control)", "tab:orange"),
    ]
    fig, (lin, log) = plt.subplots(1, 2, figsize=(12, 5))
    for column, label, colour in series:
        mean = summary[(column, "mean")].to_numpy()
        std = summary[(column, "std")].to_numpy()
        lin.plot(spreads, mean, "o-", color=colour, label=label)
        lin.fill_between(spreads, mean - std, mean + std, color=colour,
                         alpha=0.2)
        log.loglog(spreads, mean, "o-", color=colour, label=label)

    whole = summary[("data_area", "mean")].to_numpy() / N_CLUSTERS
    lin.plot(spreads, whole, "k--", label="Whole dataset hull / 3")

    # Reference line with slope 2, anchored at the first true-group point
    first = summary[("true_area", "mean")].iloc[0]
    log.loglog(spreads, first * (spreads / spreads[0]) ** 2, "k:",
               label="Reference: area ∝ spread²")

    # Plain numbers on the log x-axis instead of crowded powers of ten
    log.set_xticks([0.25, 0.5, 1.0, 2.0, 3.0])
    log.xaxis.set_major_formatter(ScalarFormatter())
    log.xaxis.set_minor_formatter(NullFormatter())

    lin.set_title("Cluster area vs spread (shaded: ±1 std)")
    log.set_title("Same data on log-log axes")
    for ax in (lin, log):
        ax.set_xlabel("Spread of each group (standard deviation)")
        ax.set_ylabel("Mean convex hull area per cluster")
        ax.grid(True, which="both", alpha=0.4)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_examples(seed_df, path):
    """Show K-means clusters and their convex hulls for a few spreads."""
    fig, axes = plt.subplots(1, len(EXAMPLE_SPREADS), figsize=(15, 5),
                             sharex=True, sharey=True)
    for ax, spread in zip(axes, EXAMPLE_SPREADS):
        X, labels, _ = simulate_and_cluster(seed_df, spread, seed=0)
        for c in np.unique(labels):
            points = X[labels == c]
            colour = plt.get_cmap("tab10")(c)
            ax.scatter(points[:, 0], points[:, 1], s=10, color=colour)
            if len(points) >= 3:
                hull = ConvexHull(points)
                outline = np.append(hull.vertices, hull.vertices[0])
                ax.plot(points[outline, 0], points[outline, 1], color=colour)
        ax.scatter(CENTRES_X, CENTRES_Y, c="black", marker="x", s=80,
                   label="True centres")
        area = mean_cluster_area(X, labels)
        ax.set_title(f"Spread {spread}: mean hull area {area:.0f}")
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.4)
    axes[0].set_ylabel("y")
    axes[0].legend(loc="upper left")
    fig.suptitle("K-means clusters and their convex hulls")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def main():
    """Run the experiment, print the results and save the plots."""
    seed_df = make_seed_df()
    print(f"Running {len(SPREADS)} spreads x {N_REPEATS} repeats "
          f"({N_CLUSTERS} groups of {POINTS_PER_CLUSTER} points)...")
    results = run_experiment(seed_df)
    summary = summarise(results)

    spreads = summary.index.to_numpy()
    exponents = {
        "K-means clusters": power_law_exponent(
            spreads, summary[("kmeans_area", "mean")]),
        "True groups": power_law_exponent(
            spreads, summary[("true_area", "mean")]),
    }
    print_summary(summary, exponents)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    paths = [os.path.join(OUTPUT_DIR, "area_vs_spread.png"),
             os.path.join(OUTPUT_DIR, "example_hulls.png")]
    plot_area_vs_spread(summary, paths[0])
    plot_examples(seed_df, paths[1])
    print("\nPlots saved to:")
    for path in paths:
        print(f"  {path}")

    # Display only after all results are computed and saved
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
