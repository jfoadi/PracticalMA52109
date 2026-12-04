"""Show how density-based grouping handles the two patterned datasets."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cluster_maker.algorithms import density_based_clustering, kmeans


DATASETS = [("difficult_data01.csv", 6), ("difficult_data02.csv", 12)]


def cluster_summary(labels):
    """Return group sizes and the number of points marked as noise."""
    cluster_ids = sorted(set(labels) - {-1})
    sizes = [int(np.sum(labels == cluster_id)) for cluster_id in cluster_ids]
    noise_count = int(np.sum(labels == -1))
    return len(cluster_ids), sizes, noise_count


def plot_groups(axis, points, labels, title):
    """Plot each found group in its own colour, with noise shown in grey."""
    noise = labels == -1
    axis.scatter(points[~noise, 0], points[~noise, 1], c=labels[~noise],
                 cmap="tab20", s=10)
    if np.any(noise):
        axis.scatter(points[noise, 0], points[noise, 1], c="gray", s=12,
                     label="Noise (-1)")
        axis.legend(loc="best")
    axis.set_title(title)
    axis.set_xlabel("X1")
    axis.set_ylabel("X2")
    axis.set_aspect("equal", adjustable="datalim")


def main():
    """Compare K-means and density grouping, then save the plots."""
    figure, axes = plt.subplots(len(DATASETS), 2, figsize=(10, 8))

    for row, (filename, expected_k) in enumerate(DATASETS):
        data_path = PROJECT_ROOT / "data" / filename
        data = pd.read_csv(data_path)
        points = data[["X1", "X2"]].to_numpy(dtype=float)

        # K-means needs the number of groups in advance. Density clustering
        # instead follows connected neighbourhoods and can leave noise ungrouped.
        kmeans_labels, _ = kmeans(points, k=expected_k, random_state=42)##k_means shoud focus on density labelling
        density_labels = density_based_clustering(points)

        print(f"\n{filename} ({len(points)} points)")
        _, kmeans_sizes, _ = cluster_summary(kmeans_labels)
        print(f"  K-means (k={expected_k}) group sizes: {kmeans_sizes}")
        density_count, density_sizes, noise_count = cluster_summary(density_labels)
        print(f"  Density clustering: {density_count} groups, sizes {density_sizes}, "
              f"{noise_count} noise points")

        plot_groups(axes[row, 0], points, kmeans_labels, f"K-means (k={expected_k})")
        plot_groups(axes[row, 1], points, density_labels, "Density-based groups")

    figure.suptitle("Centroid-based and density-based clustering")
    figure.tight_layout()
    output_path = PROJECT_ROOT / "demo_output" / "cluster_difficult.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nComparison plot saved to {output_path}")


if __name__ == "__main__":
    main()
