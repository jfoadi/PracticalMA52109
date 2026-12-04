####
## Interactive intro to clustering.
## User creates dataset, choosing how to cluster,
## and sees result.
##
## Uses dataframe_builder, preprocessing, algorithms, evaluation, and plotting_clustered
####

# Importing dependencies
import numpy as np
import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.preprocessing import standardise_features
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn, elbow_curve
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow



def ask_int(prompt, low, high, default):
    # Ask for an integer bewteen low and high, Enter = default.
    while True:
        answer = input(f"{prompt} [{low} - {high}, default {default}]: ").strip()

        if answer == "":
            return default
        if answer.isdigit() and low <= int(answer) <= high:
            return int(answer)

        print(f"Please enter a whole number from {low} to {high}.")


def ask_yes_no(prompt):
    # Ask a yes or no question, Enter = yes
    return input(f"{prompt} [Y/N]: ").strip().lower() not in ("n", 'no')


def make_data():
    # Let the user design a dataset with hidden groups
    print("\n=== Step 1: Create Data ===")
    n_groups = ask_int("How many hidden groups?", 2, 6, 3)
    spread = ask_int("How spread out are the groups? (1 = Not very, 5 = Very)", 1, 5, 1)
    stretch = ask_int("Multiply x by (mimicing differing units)", 1, 50, 1)

    # Place the group centers evenly around a circle
    angles = np.linspace(0, 2 * np.pi, n_groups, endpoint = False)
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": list(5 * np.cos(angles))},
        {"name": "y", "reps": list(5 * np.sin(angles))},
    ])
    data = simulate_data(seed_df, n_points= 300, cluster_std= 0.5 * spread, random_state= 1 )
    data["x"] *= stretch
    return data, n_groups


def main():
    print("=== Welcome to the clustering demo... ===")
    print("Clustering finds groups within data, using K-means, which assigns k centers to the data," \
    "moving each point to its nearest one, and moves each center to the middle of its gorup")
    print("Close each plot to continue")

    data, n_groups = make_data()
    X_raw = data[["x", "y"]].to_numpy(dtype = float)

    while True:
        print("\n === Step 2: How to Cluster ===")
        print("Standardising rescales x and y sp both count equally")
        X = standardise_features(X_raw) if ask_yes_no("Standardise the data?") else X_raw

        if ask_yes_no("Show the elbow curve to help choose k?"):
            k_values = list(range(1, 9))
            inertias = elbow_curve(X, k_values, random_state= 42, use_sklearn= False)
            plot_elbow(k_values, [inertias[k] for k in k_values])

            print("Look for the 'elbow: aftr it, more groups barely help")
            plt.show()

        k = ask_int("How many groups (k) should K-means look for?", 1, 10, 3)
        labels, centroids = kmeans(X, k = k, random_state= 42)

        print("\n === Results! ===")
        print(f"Inertia (lower = tighter groups): {compute_inertia(X, labels, centroids):.2f}")
        if k > 1:
            sil = silhouette_score_sklearn(X, labels)
            print(f"Silhouette (-1 ro 1, higher = better separated): {sil:.3f}")
        print(f"You created {n_groups} groups and asked for {k}.")


        plot_clusters_2d(X, labels, centroids = centroids, title = f"K-means with k = {k}")
        plot_clusters_2d(X, data["true_cluster"].to_numpy(), title = "The true groups")
        plt.show()

        if not ask_yes_no("Trye again with different choices?"):
            break
        if ask_yes_no("Create a new dataset as well?"):
            data, n_groups = make_data()
            X_raw = data[["x", "y"]].to_numpy(dtype = float)

if __name__ == "__main__":
    main()
