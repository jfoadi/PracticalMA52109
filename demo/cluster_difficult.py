import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.algorithms import distance_clustering


# Test the algorithm on both difficult datasets.
datasets = [
    "data/difficult_data01.csv",
    "data/difficult_data02.csv"
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, path in zip(axes, datasets):
    df = pd.read_csv(path)
    X = df[["X1", "X2"]].to_numpy()

    # Cluster observations using their distances from one another.
    labels = distance_clustering(X, threshold=0.08)
    n_clusters = len(np.unique(labels))

    print(f"{path}: {n_clusters} clusters identified")

    # Colour observations according to their assigned cluster.
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab20", s=12)
    ax.set_title(f"{path}: {n_clusters} clusters")
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.set_aspect("equal")

plt.tight_layout()
plt.savefig("demo/cluster_difficult.png", dpi=150)
plt.show()