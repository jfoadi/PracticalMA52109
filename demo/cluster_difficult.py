####
##  clustermaker clustering difficult patterned data
##
##. demonstrates the new pattern_clustering algorith on data/difficult_data1.csv and data2
##
##
####

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from cluster_maker.algorithms import kmeans, pattern_clustering
from cluster_maker.evaluation import silhouette_score_sklearn

DATASETS = ["data/difficult_data01.csv", "data/difficult_data02.csv"]

if __name__ == "__main__":
    fig, axes = plt.subplots(len(DATASETS), 2, figsize = (11, 10))

    for row, path in zip(axes, DATASETS):
        X = pd.read_csv(path)[["X1", "X2"]].to_numpy(dtype = float)

        # new algorithm numbewr of clusters found automatically
        labels, centroids = pattern_clustering(X)
        k_found = len(centroids)
        sil_new = silhouette_score_sklearn(X, labels)

        # plain k means with SAME k, single ranfom start for comparison
        km_labels, km_centroids = kmeans(X, k = k_found, random_state = 0)
        sil_km = silhouette_score_sklearn(X, km_labels)

        print(f"{path}: pattern_clustering found {k_found} clusters"
              f"(sizes {np.bincount(labels.tolist())})")
        print(f"   silhouette  pattern_clustering = {sil_new:.3f}, "
              f"kmeans (k={k_found}) = {sil_km:.3f}")

        for ax, lab, cen, name, sil in [
            (row[0], km_labels, km_centroids, f"K-means, k = {k_found}", sil_km),
            (row[1], labels, centroids, f"pattern_clustering ({k_found} found)", sil_new),
        ]:
            ax.scatter(X[:, 0], X[:, 1], c=lab, cmap="tab20", s=8)
            ax.scatter(cen[:, 0], cen[:, 1], c="black", marker="x", s=80)
            ax.set_title(f"{path.split('/')[-1]}: {name}\nsilhouette = {sil:.3f}")
            ax.set_aspect("equal")

    fig.tight_layout()
    fig.savefig("demo/cluster_difficult.png", dpi=150)
    print("Figure saved to demo/cluster_difficult.png")
    plt.show()
