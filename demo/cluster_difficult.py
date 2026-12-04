"""Demonstrate regular-pattern clustering on both difficult datasets.

Run from the project root:
    python demo/cluster_difficult.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import regular_pattern_clustering
from cluster_maker.plotting_clustered import plot_clusters_2d


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = (
    PROJECT_ROOT / "data" / "difficult_data01.csv",
    PROJECT_ROOT / "data" / "difficult_data02.csv",
)


def main() -> None:
    """Cluster both datasets and display the discovered groups."""
    for data_path in DATA_FILES:
        data = pd.read_csv(data_path)
        points = data[["X1", "X2"]].to_numpy(dtype=float)
        labels, centroids = regular_pattern_clustering(points)
        cluster_sizes = np.bincount(labels)

        print(
            f"{data_path.name}: found {len(centroids)} clusters; "
            f"cluster sizes: {cluster_sizes.tolist()}"
        )
        plot_clusters_2d(
            points,
            labels,
            centroids=centroids,
            title=f"Regular-pattern clustering: {data_path.name}",
        )

    #if "agg" not in plt.get_backend().lower():
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
