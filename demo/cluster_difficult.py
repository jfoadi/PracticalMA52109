### Prasidhee Hathi 04/12/2026
## cluster_maker: demo for clustering regular/non-globular 2D patterns
## Demonstrates `neighbourhood_cluster` on `data/difficult_data01.csv`
## and `data/difficult_data02.csv`, compared against standard K-means.
## Run from the project root:
##     python demo/cluster_difficult.py
###

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import kmeans, neighbourhood_cluster


def _load_2d_dataset(csv_path: Path) -> Tuple[np.ndarray, list[str]]:
    """Load the first two numeric columns from a CSV dataset."""
    df = pd.read_csv(csv_path)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        raise ValueError(f"{csv_path} must contain at least two numeric columns.")
    cols = numeric_cols[:2]
    X = df[cols].to_numpy(dtype=float)
    return X, cols


def _summarise_labels(name: str, labels: np.ndarray) -> None:
    """Print how many clusters were found and how many points fall in each."""
    unique, counts = np.unique(labels, return_counts=True)
    summary_str = ", ".join(f"cluster {u}: {c}" for u, c in zip(unique, counts))
    print(f"  {name:22s} -> {len(unique)} group(s) [{summary_str}]")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    datasets = [
        project_root / "data" / "difficult_data01.csv",
        project_root / "data" / "difficult_data02.csv",
    ]

    fig, axes = plt.subplots(len(datasets), 3, figsize=(15, 4.8 * len(datasets)))
    if len(datasets) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, path in enumerate(datasets):
        X, cols = _load_2d_dataset(path)
        print(f"\nDataset: {path.name} (n={X.shape[0]}, features={cols})")

        # Run the new pattern-aware clustering algorithm
        new_labels, new_centroids = neighbourhood_cluster(
            X,
            eps=None,
            min_samples=4,
            standardise=True,
            assign_unassigned=True,
        )
        _summarise_labels("neighbourhood_cluster", new_labels)

        # Compare against standard K-means using the number of clusters found
        k_est = max(2, int(len(np.unique(new_labels))))
        km_labels, km_centroids = kmeans(X, k=k_est, random_state=42)
        _summarise_labels(f"kmeans (k={k_est})", km_labels)

        ax_raw, ax_km, ax_new = axes[row_idx]

        #adding to make grid layout better

        # Column 1: Unclustered 2D points
        ax_raw.scatter(X[:, 0], X[:, 1], s=14, color="slategray", alpha=0.8)
        ax_raw.set_title(f"{path.name} — Raw 2D Points")
        ax_raw.set_xlabel(cols[0])
        ax_raw.set_ylabel(cols[1])
        ax_raw.grid(True, alpha=0.3)

        # Column 2: Standard K-means result
        ax_km.scatter(X[:, 0], X[:, 1], c=km_labels, cmap="tab10", s=14, alpha=0.85)
        ax_km.scatter(
            km_centroids[:, 0],
            km_centroids[:, 1],
            c="red",
            marker="x",
            s=90,
            linewidths=2,
            label="Centroids",
        )
        ax_km.set_title(f"{path.name} — K-Means (k={k_est})")
        ax_km.set_xlabel(cols[0])
        ax_km.set_ylabel(cols[1])
        ax_km.grid(True, alpha=0.3)
        ax_km.legend(loc="best")

        # Column 3: New neighbourhood clustering result
        ax_new.scatter(X[:, 0], X[:, 1], c=new_labels, cmap="tab10", s=14, alpha=0.85)
        ax_new.scatter(
            new_centroids[:, 0],
            new_centroids[:, 1],
            c="black",
            marker="+",
            s=100,
            linewidths=2,
            label="Cluster means",
        )
        ax_new.set_title(f"{path.name} — neighbourhood_cluster")
        ax_new.set_xlabel(cols[0])
        ax_new.set_ylabel(cols[1])
        ax_new.grid(True, alpha=0.3)
        ax_new.legend(loc="best")

    fig.suptitle("Clustering Regular / Non-Globular 2D Patterns", fontsize=14)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()