###
## cluster_experiment: dispersion vs cluster area experiment
## December 2026
###

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans

DIR = Path("demo_output")


def generate_data(n_points: int, spread: float) -> pd.DataFrame:
    """Generate a 2D dataset around 3 fixed centres with given dispersion."""
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [-5.0, 0.0, 5.0]}, # Arbitrary points 
        {"name": "y", "reps": [-5.0, 5.0, -3.0]},
    ])
    return simulate_data(seed_df, n_points=n_points, cluster_std=spread)


def clustering_and_area(df: pd.DataFrame, k: int) -> float:
    """Cluster 2D points with K-means and return the mean ConvexHull cluster area."""
    X = df[["x", "y"]].to_numpy(dtype=float)
    labels, _ = kmeans(X, k=k)

    areas = []
    for cid in range(k):
        pts = X[labels == cid]
        # In 2D, ConvexHull.volume gives the enclosed polygon area
        area = float(ConvexHull(pts).volume) if len(pts) >= 3 else 0.0
        areas.append(area)

    return float(np.mean(areas))


def generate_plot(spreads: list[float], mean_areas: list[float]) -> Path:
    """Save a line plot showing mean cluster area against data dispersion."""
    DIR.mkdir(parents=True, exist_ok=True)
    plot_path = DIR / "dispersion_vs_area.png"

    fig, ax = plt.subplots()
    ax.plot(spreads, mean_areas)
    ax.set_xlabel("Dispersion")
    ax.set_ylabel("Mean Cluster Area")
    ax.set_title("Effect of Data Dispersion on K-Means Cluster Area")
    ax.grid(True)

    fig.savefig(plot_path)
    plt.close(fig)
    return plot_path


def main() -> None:
    """Run the dispersion experiment and save graphical results."""
    spreads = [0.2, 0.5, 0.8, 1.2, 1.6, 2.0, 2.5] # Insightful spread values for the experiment!
    mean_areas = []

    # Make a table of results too
    print("Dispersion (std) | Mean Cluster Area")
    print("-" * 36)
    for spread in spreads:
        df = generate_data(n_points=300, spread=spread)
        area = clustering_and_area(df, k=3)
        mean_areas.append(area)
        print(f"{spread:16.2f} | {area:17.3f}")

    plot_path = generate_plot(spreads, mean_areas)
    print(f"\nPlot saved to: {plot_path}")


if __name__ == "__main__":
    main()
