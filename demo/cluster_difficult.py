###
## cluster_difficult: demo for difficult pattern datasets
## December 2026
###

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import pattern_clustering
from cluster_maker.plotting_clustered import plot_clusters_2d

DIR = Path("demo_output")


def load_data(csv_path: Path) -> np.ndarray:
    """Load X1 and X2 coordinates from a CSV file."""
    df = pd.read_csv(csv_path)
    return df[["X1", "X2"]].to_numpy(dtype=float)  # Extract 2D coordinates as a float NumPy array...


def clustering(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run pattern_clustering on the 2D coordinates."""
    return pattern_clustering(X)


def generate_plot(X: np.ndarray, labels: np.ndarray, name: str) -> Path:
    """Save a 2D cluster scatter plot."""
    DIR.mkdir(parents=True, exist_ok=True)
    plot_path = DIR / f"{name}_clustered.png"

    n_clusters = len(np.unique(labels))
    fig, _ = plot_clusters_2d(
        X,
        labels,
        centroids=None,  # Remove centroids!
        title=f"{name} ({n_clusters} clusters found)",
    )
    fig.savefig(plot_path)
    plt.close(fig)
    return plot_path


def main() -> None:
    """Cluster difficult_data01.csv and difficult_data02.csv and save plots."""
    datasets = [Path("data/difficult_data01.csv"), Path("data/difficult_data02.csv")]

    for csv_path in datasets:
        X = load_data(csv_path)
        labels, centroids = clustering(X)
        plot_path = generate_plot(X, labels, csv_path.stem)

        print(f"{csv_path.name}: found {len(centroids)} clusters, saved to {plot_path}")


if __name__ == "__main__":
    main()
