###

## MA52109 Practical - Task 4
##
## QUESTION: how does the dispersion (spread) of simulated 2D data
## affect the area occupied by the clusters found by K-means?
##
## DESIGN OF THE EXPERIMENT
##  - Three cluster centres are fixed at the corners of a triangle
##    (define_dataframe_structure from dataframe_builder.py).
##  - The dispersion sigma (cluster_std in simulate_data) is varied
##    from 0.25 to 4.0.
##  - For each sigma, 20 datasets are simulated with different seeds,
##    so the results do not depend on one lucky/unlucky dataset.
##  - Each dataset is clustered with the K-means of cluster_maker (k = 3).
##  - The area of each cluster is the area of its convex hull
##    (the smallest convex polygon containing all its points),
##    computed with ConvexHull from scipy.spatial.
##  - Results are averaged over the 20 repetitions and plotted.
##
## OUTPUT (folder demo_output, created if missing):
##  - cluster_experiment_results.csv : table of results
##  - cluster_experiment.png         : figure with the results
##
## Run from the project root with:
##     python demo/cluster_experiment.py
###

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans
from cluster_maker.data_exporter import export_to_csv


# ----------------------------------------------------------------------
# Parameters of the experiment
# ----------------------------------------------------------------------

## I chose a triangle so all three centres are the same distance apart,
# which means no pair of clusters is easier to separate than the others.
# I repeat each sigma 20 times because one dataset alone can be lucky or unlucky.


k_clusters = 3                  # number of clusters (same as number of centres)
n_points_total = 300            # points per dataset (100 per cluster)
sigmas = np.round(np.arange(0.25, 4.01, 0.25), 2)   # dispersions to test: 0.25, 0.5, ..., 4.0, writing 4.01 to make sure 4.0 is included
n_reps = 20                     # repetitions (different seeds) for each sigma
side = 6.0                      # distance between the cluster centres
output_dir = Path("demo_output")   # folder where results are saved


def make_seed():
    """
    Create the cluster centres: the three corners of an equilateral
    triangle with side `side`, so all centres are the same distance apart.
    """
    x = [0.0, side, side / 2]
    y = [0.0, 0.0, side * np.sqrt(3) / 2]
    # Each dictionary is one feature (column); 'reps' gives one value per cluster
    return define_dataframe_structure([
        {"name": "x", "reps": x},
        {"name": "y", "reps": y},
    ])


## I measure the area with the convex hull because it is like putting a rubber
# band around the points of each cluster.
def cluster_areas(X, labels, k):
    """
    Return the area of the convex hull of each cluster.

    A convex hull needs at least 3 points that are not all on a line.
    If that is not the case, the area is taken as 0.
    """
    areas = []
    for cl in range(k):
        # Points that belong to cluster cl
        pts = X[labels == cl]
        if pts.shape[0] < 3:
            areas.append(0.0)
        else:
            try:
                 # In 2D, the 'volume' of a ConvexHull is its area
                areas.append(ConvexHull(pts).volume)
            except Exception:
                # Points all on a line: the hull has no area
                areas.append(0.0)
    return np.array(areas)


def run_experiment(seed_df):
    """
    For every sigma and every repetition:
    simulate data, cluster it with K-means and measure the hull areas.
    Returns a DataFrame with one row per (sigma, repetition).
    """
    rows = []
    for sigma in sigmas:
        for rep in range(n_reps):
            # Simulate data around the centres; the seed changes with rep
            data = simulate_data(
                seed_df, n_points=n_points_total, cluster_std=sigma, random_state=rep
            )
            X = data[["x", "y"]].to_numpy()

            # K-means from cluster_maker
            labels, _ = kmeans(X, k=k_clusters, random_state=rep)
            areas = cluster_areas(X, labels, k_clusters)

            # Hull areas of the TRUE groups, for comparison
            true_areas = cluster_areas(X, data["true_cluster"].to_numpy(), k_clusters)
            # I also measure the true groups so I can see when K-means starts
            # to cut the real groups into pieces.

            # Store the results of this run as one row
            rows.append({
                "sigma": sigma,
                "rep": rep,
                "mean_area": areas.mean(),               # mean area of a K-means cluster
                "total_area": areas.sum(),               # total area of the 3 clusters
                "true_mean_area": true_areas.mean(),     # mean area of a true group (points grouped by 'true_cluster')
                "data_hull_area": ConvexHull(X).volume,  # area of the whole dataset
            })
    return pd.DataFrame(rows)


def summarise(raw):
    """
    Average the results over the repetitions, for each sigma.
    Also compute the standard deviation of the mean area.
    """
    summary = raw.groupby("sigma").agg(
        mean_area=("mean_area", "mean"),
        mean_area_sd=("mean_area", "std"),
        total_area=("total_area", "mean"),
        true_mean_area=("true_mean_area", "mean"),
        data_hull_area=("data_hull_area", "mean"),
    ).reset_index()
    # If the area grows like sigma^2, this ratio stays constant
    summary["mean_area_over_sigma2"] = summary["mean_area"] / summary["sigma"] ** 2
    return summary


def make_figure(seed_df, summary):
    """Figure with 6 panels: 3 examples (top) and 3 plots of the results (bottom)."""
    fig = plt.figure(figsize=(14, 9))

    # --- Top row: one example dataset for a small, medium and large sigma,
    #     with the K-means clusters and their convex hulls drawn
    for i, sigma in enumerate([0.5, 1.5, 3.0]):
        ax = plt.subplot(2, 3, i + 1)
        data = simulate_data(seed_df, n_points=n_points_total, cluster_std=sigma,
                             random_state=0)
        X = data[["x", "y"]].to_numpy()
        labels, centroids = kmeans(X, k=k_clusters, random_state=0)

        # Points coloured by cluster
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", vmin=0, vmax=9,
                   s=10, alpha=0.8)
        # Outline of each convex hull: join its corner points and close the loop
        for cl in range(k_clusters):
            pts = X[labels == cl]
            if pts.shape[0] >= 3:
                hull = ConvexHull(pts)
                loop = np.append(hull.vertices, hull.vertices[0])
                ax.plot(pts[loop, 0], pts[loop, 1], "k-", lw=1)
        # Centroids as red crosses
        ax.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="x", s=80)
        ax.set_title(f"sigma = {sigma}: K-means clusters and hulls")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="datalim")   # same scale on both axes

    # --- Bottom left: mean cluster area against sigma (error bars = 1 SD),
    #     compared with the area of the true groups
    ax = plt.subplot(2, 3, 4)
    ax.errorbar(summary["sigma"], summary["mean_area"], yerr=summary["mean_area_sd"],
                fmt="o-", capsize=3, label="K-means clusters")
    ax.plot(summary["sigma"], summary["true_mean_area"], "s--",
            label="true groups")
    ax.set_xlabel("dispersion sigma")
    ax.set_ylabel("mean convex hull area per cluster")
    ax.set_title("Cluster area vs dispersion")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # --- Bottom middle: same data on log-log axes.
    #     A power law area ~ sigma^p is a straight line with slope p;
    #     the dotted line shows slope 2 for comparison.
    ax = plt.subplot(2, 3, 5)
    ax.loglog(summary["sigma"], summary["mean_area"], "o-", label="K-means clusters")
    ref = summary["mean_area"].iloc[0] * (summary["sigma"] / summary["sigma"].iloc[0]) ** 2
    ax.loglog(summary["sigma"], ref, "k:", label="slope 2 (area ~ sigma^2)")
    ax.set_xlabel("sigma (log scale)")
    ax.set_ylabel("mean area (log scale)")
    ax.set_title("Log-log view")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    # --- Bottom right: area / sigma^2 (flat if the area grows exactly like sigma^2)
    ax = plt.subplot(2, 3, 6)
    ax.plot(summary["sigma"], summary["mean_area_over_sigma2"], "o-")
    ax.set_xlabel("dispersion sigma")
    ax.set_ylabel("mean area / sigma^2")
    ax.set_title("Departure from area ~ sigma^2")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # Create the cluster centres
    seed_df = make_seed()
    print("Cluster centres:")
    print(seed_df)

    # Run the experiment and average over the repetitions
    raw = run_experiment(seed_df)
    summary = summarise(raw)

    #    # Fit a straight line to log(area) against log(sigma) with LinearRegression
    # (as in simpleLR.py). Since area = c * sigma^p means
    # log(area) = log(c) + p*log(sigma), the slope of the line is the exponent p.
    # I expected p = 2: spreading the points by sigma in x and y multiplies the area by sigma^2.
    from sklearn.linear_model import LinearRegression

    for label, mask in [("sigma <= 1", summary["sigma"] <= 1.0),
                        ("all sigma", summary["sigma"] > 0)]:
        log_sigma = pd.DataFrame({"log_sigma": np.log(summary.loc[mask, "sigma"])})  # X must be 2D
        log_area = np.log(summary.loc[mask, "mean_area"])                            # y is 1D
        model = LinearRegression()
        model.fit(log_sigma, log_area)
        p = model.coef_[0]                # slope = exponent p
        c = np.exp(model.intercept_)      # intercept = log(c)
        print(f"Power-law fit ({label}): area ~ {c:.2f} * sigma^{p:.2f}")

    # Print the table of results
    pd.set_option("display.width", 120)
    print(f"\nResults (averaged over {n_reps} repetitions):")
    print(summary.round(3).to_string(index=False))

    # Save the table and the figure in demo_output
    output_dir.mkdir(exist_ok=True)
    export_to_csv(summary.round(5), str(output_dir / "cluster_experiment_results.csv"))
    fig = make_figure(seed_df, summary)
    fig.savefig(output_dir / "cluster_experiment.png", dpi=150)
    print(f"\nResults and figure saved in {output_dir.resolve()}")
    plt.show()