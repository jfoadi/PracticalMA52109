###
## cluster_maker: projection-product K-means on difficult datasets
## November 2026
##
## This program applies projection-product K-means to two difficult datasets,
## finding projection directions and clustering along them.
##
## The program performs the following operations:
## 1. Loads each dataset and selects its two-dimensional features.
## 2. Finds product clusters and reports projection metrics.
## 3. Plots the clusters and saves each figure.
###

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import projection_product_kmeans


RANDOM_SEED = 42
K_VALUES = range(2, 8)
SILHOUETTE_SAMPLE_SIZE = 300
DATA_FILES = ("difficult_data01.csv", "difficult_data02.csv")


def main():
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "demo_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename in DATA_FILES:
        data = pd.read_csv(root / "data" / filename)
        X = data[["X1", "X2"]].to_numpy(dtype=float)
        labels, details = projection_product_kmeans(
            X,
            k_values=K_VALUES,
            random_state=RANDOM_SEED,
            silhouette_sample_size=SILHOUETTE_SAMPLE_SIZE,
        )
        centroids = np.vstack(
            [X[labels == cluster].mean(axis=0) for cluster in np.unique(labels)]
        )

        fig, ax = plt.subplots(figsize=(7, 6))
        scatter = ax.scatter(
            X[:, 0],
            X[:, 1],
            c=labels,
            cmap="tab20",
            s=16,
            alpha=0.8,
        )
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            marker="x",
            color="black",
            s=80,
            label="Product-cluster centres",
        )
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_title(f"{filename}: {details['n_clusters']} product clusters")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.colorbar(scatter, ax=ax, label="Cluster label")

        for direction_name in ("primary", "secondary"):
            direction = details[direction_name]
            print(
                f"{filename} {direction_name}: angle={direction['angle']:.0f}°, "
                f"k={direction['k']}, silhouette={direction['silhouette']:.3f}"
            )
        print(f"{filename}: {details['n_clusters']} product clusters")

        output_path = output_dir / f"{Path(filename).stem}_projection_product.png"
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        print(f"Plot saved to {output_path}.")

    plt.show()


if __name__ == "__main__":
    main()
