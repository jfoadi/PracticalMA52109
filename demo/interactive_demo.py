###
# Interactive Demo for `cluster_maker`
###

# Note: Idea for this demo came from https://mpascucci.altervista.org/teaching/courses/JCU_CS102/examples/k_means/
# and https://www.projectpro.io/recipes/create-simulated-data-for-clustering-in-python'

import matplotlib.pyplot as plt
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.preprocessing import select_features, standardise_features
from cluster_maker.algorithms import kmeans
from cluster_maker.plotting_clustered import plot_clusters_2d

if __name__ == "__main__":
    print("An interactive demonstration of the `cluster_maker` package aimed at first-year undergraduate students\n")

    chosen_number = float(input("Firstly, choose how spread out you want the groups to be: "))
    df = define_dataframe_structure([
        {"name": "x", "reps": [-4.0, 0.0, 9.0]},
        {"name": "y", "reps": [-3.0, 2.0, -5.0]},])
    df = simulate_data(df, n_points=250, cluster_std=chosen_number, random_state=53)

    X = select_features(df, ["x", "y"]).to_numpy(dtype=float)
    std = input("Do you want to standardise the data? Answer with y/n: ").strip().lower()
    if std == "y":
        X = standardise_features(X)

    k = int(input("Select how many clusters (k) to find: ") or 3)
    labels, centroids = kmeans(X, k=k, random_state=53)

    plot_clusters_2d(X, labels, centroids=centroids, title=f"cluster_maker result (k={k}, spread={chosen_number})")
    plt.show()