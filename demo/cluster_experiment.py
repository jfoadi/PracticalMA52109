"""Explore how spreading simulated points changes K-means cluster area.

We simulate points around three fixed centres, vary ``cluster_std`` to change
their spread, and use K-means to group them. A convex hull wraps around each
group; in two dimensions, ``hull.volume`` is the area inside that boundary.
Repeating each setting with several random seeds gives a steadier comparison.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull, QhullError

# Direct script runs put ``demo/`` on the import path, so add the project root
# as well to make the neighbouring ``cluster_maker`` package importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from cluster_maker.algorithms import kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data


DISPERSIONS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
# Multiple seeds help show the trend across random samples, not just one draw.
SEEDS = range(10)
N_POINTS = 300
CLUSTERS = 3


def get_hull(points):
    """Find the convex outline around a group, or return None if it has no area.

    A 2D hull needs at least three points, and they cannot all lie on one line.
    SciPy raises ``QhullError`` for collinear points; returning ``None`` lets
    the experiment count that group's area as zero and continue.
    """
    # Fewer than three points cannot form a polygon.
    if len(points) < 3:
        return None
    try:
        # SciPy's ``volume`` property is the polygon area in two dimensions.
        return ConvexHull(points)
    except QhullError:
        return None


def main():
    """Compare hull areas across dispersion levels and save a two-panel plot.

    Each level is averaged over several simulations. The left panel shows the
    area trend; the right shows one high-dispersion sample with its K-means
    groups and hull outlines.
    """
    # Each row gives a fixed (x, y) centre; only the point spread changes.
    centres = define_dataframe_structure([
        {"name": "x", "reps": [-5, 0, 5]},
        {"name": "y", "reps": [-3, 5, -3]},
    ])
    average_areas = []
    example = None

    print("Mean K-means cluster area at different data dispersions")
    print(f"Each value averages {len(SEEDS)} runs of {N_POINTS} points.\n")
    print("Dispersion    Mean area per cluster")

    for dispersion in DISPERSIONS:
        # Keep each run's mean so we can average over random variation below.
        run_averages = []
        for seed in SEEDS:
            # A larger standard deviation spreads points farther from centres. This is less a comment on the code and more a comment on the output
            data = simulate_data(
                centres, n_points=N_POINTS, cluster_std=dispersion, random_state=seed
            )
            points = data[["x", "y"]].to_numpy(dtype=float)
            labels, _ = kmeans(points, k=CLUSTERS, random_state=seed)

            # Measure the area around each K-means group.
            areas = []
            for cluster_id in range(CLUSTERS):
                hull = get_hull(points[labels == cluster_id])
                # Missing or collinear hulls have no enclosed area.
                areas.append(hull.volume if hull is not None else 0.0)
            run_averages.append(np.mean(areas))

            # Save one high-spread sample for the example panel.
            if dispersion == DISPERSIONS[-1] and seed == 0:
                example = points, labels

        # Averaging seeds makes the dispersion levels easier to compare.
        average_areas.append(float(np.mean(run_averages)))
        print(f"{dispersion:10.2f}    {average_areas[-1]:21.2f}")

    # The left panel summarizes all runs; the right shows one example grouping.
    figure, (area_axis, example_axis) = plt.subplots(1, 2, figsize=(11, 4.5))
    area_axis.plot(DISPERSIONS, average_areas, marker="o")
    area_axis.set(title="Average hull area", xlabel="Dispersion (cluster_std)",
                  ylabel="Mean area per cluster")
    area_axis.grid(True, alpha=0.3)

    points, labels = example
    # Colours show K-means assignments; the lines mark each group's hull.
    example_axis.scatter(points[:, 0], points[:, 1], c=labels, cmap="tab10", s=14, alpha=0.65)
    for cluster_id in range(CLUSTERS):
        group = points[labels == cluster_id]
        hull = get_hull(group)
        if hull is not None:
            # Repeat the first vertex to close the outline back to its start.
            boundary = np.append(hull.vertices, hull.vertices[0])
            example_axis.plot(group[boundary, 0], group[boundary, 1], linewidth=2)
    example_axis.set(title=f"K-means groups at dispersion {DISPERSIONS[-1]:g}",
                     xlabel="x", ylabel="y")
    example_axis.set_aspect("equal", adjustable="datalim")

    figure.suptitle("Greater dispersion usually means larger cluster areas")
    figure.tight_layout()
    # Saving the plot works in headless environments and never blocks the run.
    output_path = PROJECT_ROOT / "demo_output" / "cluster_area_experiment.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to {output_path}")


if __name__ == "__main__":
    main()
