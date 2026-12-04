### 
## Interactive demo for clustering
## An interactive introduction to clustering. 
## Users generate their own 2D data, explore it, run K-means 
## with a chosen number of clusters, and use the elbow method 
## to help choose that number
##
## Run from the project root directory with:
## python demo/interactive_demo.py
###

import math

import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.data_analyser import calculate_descriptive_statistics
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn, elbow_curve
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow

RANDOM_SEED = 42  # fixed seed so results are reproducible


def ask_number(prompt, default, minimum, maximum, cast=int):
    """
    Ask the user for a number, repeating until a valid number is given.

    Pressing Enter without input will return the default value.
    """
    while True:
        reply = input(f"{prompt} [{minimum}-{maximum}, default {default}]: ").strip()
        if reply == "":
            return default
        try:
            value = cast(reply)
        except ValueError:
            print("Invalid input. Try again.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"Please enter a number between {minimum} and {maximum}.")


def make_data():
    """
    Let the user design a 2D dataset made of groups of points.

    Returns a DataFrame with columns "x", "y" and "true_cluster" (the true group label).
    """
    print("\nEvery point in our dataset has two numbers, x and y. ")
    print("We will create some groups of points. ")
    print("Clustering will then try to find these groups by itself.\n")

    n_groups = ask_number("How many groups of points do you want to create?", default=3, minimum=1, maximum=6)
    spread = ask_number("How spread out should the groups be? (small = tight groups, large = overlapping groups)", default=1.0, minimum=0.1, maximum=5.0, cast=float)
    n_points = ask_number("How many points should we create in total?", default=100, minimum=10, maximum=1000)

    # Place the group centres evenly around a circle
    radius = 6.0
    angles = [2 * math.pi * i / n_groups for i in range(n_groups)]
    centres_x = [radius * math.cos(angle) for angle in angles]
    centres_y = [radius * math.sin(angle) for angle in angles]

    # Create a small table of group centres
    df = define_dataframe_structure([
        {"name": "x", "reps": centres_x},
        {"name": "y", "reps": centres_y}
    ])

    # Simulate the points around the centres
    data = simulate_data(df, n_points=n_points, cluster_std=spread, random_state=RANDOM_SEED)

    print(f"\nCreated {n_points} points in {n_groups} groups with spread {spread}.")
    return data


def show_data(data):
    """
    Show summary statistics and a plot of the dataset.

    The left plot shows the points as a clustering algorithm sees them (no colours). 
    The right plot reveals the true group of each point.
    """
    print("\nSummary statistics for x and y:")
    print("(mean = average value, std = how spread out the values are)\n")
    stats = calculate_descriptive_statistics(data[["x", "y"]])
    print(stats.round(2))

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11, 5))

    ax_left.scatter(data["x"], data["y"], color="grey", s=15)
    ax_left.set_title("What the computer sees")

    ax_right.scatter(data["x"], data["y"], c=data["true_cluster"], cmap="tab10", s=15)
    ax_right.set_title("The true groups (hidden from the computer)")

    for ax in (ax_left, ax_right):
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.axis("equal")

    fig.tight_layout()
    print("\nClose the plot window to continue.")
    plt.show()


def run_kmeans(data):
    """
    Let the user choose k, run K-means on the data, and show the result
    together with two measures of clustering quality.
    """
    print("\nK-means splits the points into k clusters. It starts with k")
    print("'centroids' (cluster centres), gives every point to its nearest")
    print("centroid, moves each centroid to the middle of its points, and")
    print("repeats until the centroids stop moving.\n")

    k = ask_number("How many clusters should K-means look for (k)?",
                   default=3, minimum=1, maximum=10)

    X = data[["x", "y"]].to_numpy()
    labels, centroids = kmeans(X, k=k, random_state=RANDOM_SEED)

    # Compute inertia and silhouette score
    inertia = compute_inertia(X, labels, centroids)
    print(f"\nInertia: {inertia:.1f}")
    print("  Total squared distance from each point to its centroid.")
    print("  Smaller means tighter clusters, but it always falls as k grows.")

    try:
        silhouette = silhouette_score_sklearn(X, labels)
        print(f"Silhouette score: {silhouette:.2f}")
        print("  Between -1 and 1. Near 1: clusters are well separated.")
        print("  Near 0: clusters overlap.")
    except ValueError:
        print("Silhouette score: not defined when there is only one cluster.")

    plot_clusters_2d(X, labels, centroids=centroids, title=f"K-means with k = {k}")
    print("\nClose the plot window to continue.")
    plt.show()


def choose_k(data):
    """
    Plot an elbow curve to help the user choose k for K-means.
    """
    print("\nWe run K-means for k = 1, 2, ... and plot the inertia for each.")
    print("Inertia always falls as k grows, but after the 'right' k it falls")
    print("only slowly. Look for the 'elbow' where the curve bends.\n")

    X = data[["x", "y"]].to_numpy()
    k_values = list(range(1, 11))
    inertias = elbow_curve(X, k_values, random_state=RANDOM_SEED, use_sklearn=False)

    plot_elbow(k_values, [inertias[k] for k in k_values],
               title="Elbow plot")
    print("Close the plot window to continue.")
    plt.show()


def main():
    """
    Run the interactive clustering demonstration from start to finish.
    """
    print("=" * 60)
    print("Clustering means finding groups of similar points in data")
    print("without being told what the groups are.")
    print("=" * 60)

    data = make_data()
    show_data(data)
    choose_k(data)

    run_kmeans(data)


if __name__ == "__main__":
    main()
