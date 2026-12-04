import pandas as pd
import matplotlib.pyplot as plt
from cluster_maker.algorithms import pattern_kmeans
from cluster_maker.plotting_clustered import plot_clusters_2d


def main():
    datasets = [
        ("data/difficult_data01.csv", 6, "Difficult Dataset 01"),
        ("data/difficult_data02.csv", 12, "Difficult Dataset 02"),
    ]

    for path, k, title in datasets:
        df = pd.read_csv(path)
        X = df[["X1", "X2"]].to_numpy(dtype=float)

        labels, centroids = pattern_kmeans(X, k=k, random_state=42)
        fig, _ = plot_clusters_2d(X, labels, centroids=centroids, title=title)
        fig.savefig(path.replace("data/", "demo/").replace(".csv", ".png"))

    plt.show()


if __name__ == "__main__":
    main()