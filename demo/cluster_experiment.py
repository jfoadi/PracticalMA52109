####
##  How does the dispersion of simulated 2d data affect area occupied by
##  the clusters that k-means finds?
##
####

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans

K = 3
N_POINTS = 300
N_REPEATS = 20
STD_VALUES = np.linspace(0.25, 5.0, 20)


def cluster_hull_areas(X, labels, k):
    # return the coonvex-hull area of each cluster
    areas = []
    for c in range(k):
        points = X[labels == c]

        if len(points) >= 3:
            areas.append(ConvexHull(points).volume)
    return areas


def run_once(seed_df, std, seed):
    # Simulate one dataset, cluster it and return (X, labels, mean hull area)
    data = simulate_data(seed_df, n_points = N_POINTS, cluster_std= std, random_state= seed)
    X = data[['x', 'y']].to_numpy(dtype = float)
    labels, _ = kmeans(X, k = K, random_state= seed)
    return X, labels, np.mean(cluster_hull_areas(X, labels, K))


if __name__ == "__main__":
    # three well separated centres (an eqalateral triangle of side 6)
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [0.0, 6.0, 3.0]},
        {"name": "y", "reps": [0.0, 0.0, 6.0 * np.sqrt(3) / 2]},
    ])

    means, sds = [], []

    for std in STD_VALUES:
        areas = [run_once(seed_df, std, seed)[2] for seed in range(N_REPEATS)]
        means.append(np.mean(areas))
        sds.append(np.std(areas))
    means, sds = np.array(means), np.array(sds)

    print(f"{'cluster_std':>12} {'mean area':>12} {"sd":>10} {"area/sd^2":>12}")
    for s,m,d in zip(STD_VALUES, means, sds):
        print(f"{s:12.2f} {m:12.2f} {d:10.2f} {m / s ** 2:12.2f}")

    fig, axes = plt.subplots(2, 2, figsize = (11, 9))

    # a) mean cluster against dispersion
    ax = axes[0,0]
    ax.errorbar(STD_VALUES, means, yerr = sds, marker= "o", capsize = 3)
    ax.set_xlabel("Cluster_std (dispersion)")
    ax.set_ylabel("mean convex hull area per cluster")
    ax.set_title("Cluster area against dispersion")
    ax.grid(True)


    # b) area nromalised by std swuared 
    ax = axes[0,1]
    ax.errorbar(STD_VALUES, means / STD_VALUES**2, marker = "o")
    ax.set_xlabel("Cluster_std (dispersion)")
    ax.set_ylabel("mean / cluster_std$^2$")
    ax.set_title("Area relative to std$^2$")
    ax.grid(True)

    # c and d) example clussterings wiht htheir hulls, low and high dispersion
    for ax, std in zip(axes[1], [0.75, 4.0]):
        X, labels, _ = run_once(seed_df, std, seed = 0)
        ax.scatter(X[:, 0], X[:, 1], c = labels, cmap = "tab10", s = 10)

        for c in range(K):
            points = X[labels == c]
            hull = ConvexHull(points)
            loop = np.append(hull.vertices, hull.vertices[0])
            ax.plot(points[loop, 0], points[loop, 1], "k-", lw = 1)

        ax.set_aspect("equal")
        ax.set_title(f"({'c' if std < 1 else 'd'}) Example, cluster_std = {std}")

    fig.tight_layout()
    fig.savefig("demo/cluster_experiment.png", dpi = 150)
    print("Figure saved to demo/cluster_experiment.png")
    plt.show()