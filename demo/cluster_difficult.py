"""Compare K-means with pattern clustering on the two difficult datasets."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Prefer this checkout's package, even if another cluster_maker version is
# installed in the active Python environment.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cluster_maker.algorithms import kmeans, pattern_clustering


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    datasets = [
        ("difficult_data01.csv", 6),
        ("difficult_data02.csv", 12),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))

    for row, (filename, comparison_k) in enumerate(datasets):
        data = pd.read_csv(data_dir / filename)
        X = data[["X1", "X2"]].to_numpy(dtype=float)

        kmeans_labels, _ = kmeans(X, k=comparison_k, random_state=42)
        pattern_labels = pattern_clustering(X)
        found_ids = np.unique(pattern_labels[pattern_labels >= 0])
        noise_count = int(np.sum(pattern_labels == -1))

        axes[row, 0].scatter(
            X[:, 0], X[:, 1], c=kmeans_labels, cmap="tab20", s=10, alpha=0.8
        )
        axes[row, 0].set_title(f"K-means (k={comparison_k})")
        axes[row, 1].scatter(
            X[:, 0], X[:, 1], c=pattern_labels, cmap="tab20", s=10, alpha=0.8
        )
        axes[row, 1].set_title(
            f"Pattern clustering ({len(found_ids)} groups, {noise_count} noise points)"
        )

        for ax in axes[row]:
            ax.set_xlabel("X1")
            ax.set_ylabel("X2")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=0.2)

        print(
            f"{filename}: found {len(found_ids)} dense groups and "
            f"{noise_count} noise points."
        )

    axes[0, 0].set_ylabel("difficult_data01.csv\nX2")
    axes[1, 0].set_ylabel("difficult_data02.csv\nX2")
    fig.suptitle("Centroid-based K-means and regular-pattern clustering")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
