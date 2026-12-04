###
## cluster_maker: demo of auto_kmeans on regular patterns of points
## MA52109 Practical - University of Bath
## December 2026
## This file was generated with the help of Claude (Anthropic) in line with University of Bath's
## open lane assessment AI usage guidelines and then edited by me (Aniket Gharpure).
##
## This program clusters the two datasets data/difficult_data01.csv and
## data/difficult_data02.csv, whose points are arranged in regular patterns
## of compact groups.
##
## 1. Runs auto_kmeans, which chooses the number of clusters by itself.
## 2. For comparison, runs plain kmeans (one random start) with the same k.
## 3. Prints the number of clusters found and the silhouette scores.
## 4. Plots both results side by side for each dataset.
###

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.algorithms import kmeans, auto_kmeans
from cluster_maker.evaluation import silhouette_score_sklearn


if __name__ == "__main__":
    files = ["data/difficult_data01.csv", "data/difficult_data02.csv"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    for row, path in enumerate(files):
        X = pd.read_csv(path)[["X1", "X2"]].to_numpy()

        # New algorithm: k chosen automatically, best of 10 starts per k
        labels, centroids = auto_kmeans(X, k_max=20, n_init=10, random_state=42)
        k = len(centroids)

        # Plain K-means with the same k, for comparison
        labels_plain, centroids_plain = kmeans(X, k=k, random_state=42)

        print(f"\n{path}: auto_kmeans found k = {k}")
        print(f"  silhouette, plain kmeans: {silhouette_score_sklearn(X, labels_plain):.3f}")
        print(f"  silhouette, auto_kmeans:  {silhouette_score_sklearn(X, labels):.3f}")

        results = [("Plain kmeans (one random start)", labels_plain, centroids_plain),
                   ("auto_kmeans", labels, centroids)]
        for ax, (name, lab, cen) in zip(axes[row], results):
            for j in range(k):
                ax.scatter(X[lab == j, 0], X[lab == j, 1], s=10, alpha=0.7, color=plt.cm.tab20(j % 20), label=f"Cluster {j}")
            ax.scatter(cen[:, 0], cen[:, 1], c="black", marker="x", s=80, label="Centroids")
            ax.set_title(f"{path.split('/')[-1]}: {name}, k = {k}")
            ax.set_xlabel("X1")
            ax.set_ylabel("X2")
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))

    fig.tight_layout()
    plt.show()
