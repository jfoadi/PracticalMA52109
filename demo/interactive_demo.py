###
## cluster_maker: interactive demonstration of K-means clustering
## MA52109 Practical - University of Bath
## December 2026
###

"""
Interactive demonstration of the ``cluster_maker`` package for students with
no prior knowledge of clustering.

The user creates a two-dimensional dataset with a known number of groups,
clusters it with K-means using a number of clusters of their choosing, and
uses the elbow method to judge which number of clusters is most appropriate.
Each result is plotted and accompanied by a brief interpretation.

The demonstration uses the ``dataframe_builder``, ``data_analyser``,
``preprocessing``, ``algorithms``, ``evaluation`` and ``plotting_clustered``
modules. Figures are saved to the ``demo_output`` directory in the project
root and are displayed without blocking program execution.

Usage (from the project root)::

    python demo/interactive_demo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cluster_maker.algorithms import kmeans
from cluster_maker.data_analyser import calculate_descriptive_statistics
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.evaluation import compute_inertia, elbow_curve, silhouette_score_sklearn
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow
from cluster_maker.preprocessing import standardise_features


OUTPUT_DIR = Path(__file__).resolve().parent.parent / "demo_output"



def ask_number(message, default, minimum, maximum, number_type=int):
    """
    Prompt repeatedly until the user enters a number within a closed interval.

    Parameters
    ----------
    message : str
        Description of the requested quantity.
    default : int or float
        Value returned when the user presses Enter without typing.
    minimum, maximum : int or float
        Inclusive bounds on the accepted value.
    number_type : type, default int
        Either ``int`` or ``float``.

    Returns
    -------
    value : int or float
        The validated number.
    """
    while True:
        raw = input(f"{message} [{minimum}-{maximum}, default {default}]: ").strip()
        if raw == "":
            return default
        try:
            value = number_type(raw)
        except ValueError:
            print(f"  '{raw}' is not a valid number. Please try again.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"  Please enter a value between {minimum} and {maximum}.")


def ask_yes_no(message):
    """
    Prompt repeatedly until the user answers yes or no; the default is no.

    Parameters
    ----------
    message : str
        The question to be answered.

    Returns
    -------
    answer : bool
        True for yes, False for no.
    """
    while True:
        raw = input(f"{message} [y/N]: ").strip().lower()
        if raw in ("", "n", "no"):
            return False
        if raw in ("y", "yes"):
            return True
        print("  Please answer 'y' for yes or 'n' for no.")


def show_figure(fig, filename):
    """
    Save a figure to the output directory and display it without blocking.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to be saved and displayed.
    filename : str
        Name of the image file to be written in ``OUTPUT_DIR``.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.show(block=False)
    plt.pause(0.1)
    print(f"  Figure saved to {OUTPUT_DIR / filename}")


def create_dataset():
    """
    Simulate a two-dimensional dataset with user-chosen properties and plot it.

    The group centres are placed at equal intervals on a circle of radius 5,
    so that the spread of the groups alone determines how much they overlap.

    Returns
    -------
    data : pandas.DataFrame
        Simulated data with columns 'x', 'y' and 'true_cluster'.
    n_groups : int
        Number of groups used to generate the data.
    """
    print("\nSTEP 1: CREATE A DATASET")
    print("Points are generated around a number of hidden group centres. Because "
          "you choose the\ngroups, you can later check whether K-means finds them.\n")
    n_groups = ask_number("Number of hidden groups", 3, 2, 6)
    spread = ask_number("Spread of each group (larger means more overlap)", 1.0, 0.1, 5.0, float)
    n_points = ask_number("Total number of points", 300, 30, 2000)

    angles = 2 * np.pi * np.arange(n_groups) / n_groups
    centres = define_dataframe_structure([
        {"name": "x", "reps": list(5 * np.cos(angles))},
        {"name": "y", "reps": list(5 * np.sin(angles))},
    ])
    data = simulate_data(centres, n_points=n_points, cluster_std=spread, random_state=1)

    print(f"\nSummary statistics of the {n_points} simulated points:\n")
    print(calculate_descriptive_statistics(data[["x", "y"]]).round(2).to_string())

    plt.close("all")
    fig, _ = plot_clusters_2d(data[["x", "y"]].to_numpy(), data["true_cluster"].to_numpy(),
                              title=f"Simulated data: {n_groups} true groups")
    show_figure(fig, "dataset_true_groups.png")
    return data, n_groups


def run_kmeans(data, n_groups):
    """
    Cluster the data with K-means using a user-chosen number of clusters.

    The clusters found are plotted and evaluated by their inertia and
    silhouette score, and compared with the true number of groups.

    Parameters
    ----------
    data : pandas.DataFrame
        Data with columns 'x', 'y' and 'true_cluster'.
    n_groups : int
        True number of groups in the data.
    """
    print("\nSTEP 2: RUN K-MEANS")
    print("K-means divides the points into k clusters, each represented by its "
          "centre (centroid).\nIt is not told how many groups really exist; you "
          "must choose k.\n")
    k = ask_number("Number of clusters k", n_groups, 1, 10)
    print("\nStandardisation rescales x and y to mean 0 and standard deviation 1.")
    standardise = ask_yes_no("Standardise the data before clustering?")

    X = data[["x", "y"]].to_numpy()
    if standardise:
        X = standardise_features(X)
    labels, centroids = kmeans(X, k=k, random_state=42)

    print(f"\n  Inertia (sum of squared distances to the centroids): "
          f"{compute_inertia(X, labels, centroids):.1f}")
    if k > 1:
        score = silhouette_score_sklearn(X, labels)
        print(f"  Silhouette score: {score:.2f} (on a scale from -1 to 1; values near 1 "
              "indicate compact,\n  well-separated clusters, values near 0 indicate "
              "overlapping clusters)")

    if k < n_groups:
        print(f"\n  k is smaller than the true number of groups ({n_groups}), "
              "so some groups have been merged.")
    elif k > n_groups:
        print(f"\n  k is larger than the true number of groups ({n_groups}), "
              "so some groups have been split.")
    else:
        print("\n  k equals the true number of groups. If the groups are well "
              "separated, each cluster\n  should correspond to a single group.")

    plt.close("all")
    fig, _ = plot_clusters_2d(X, labels, centroids=centroids,
                              title=f"Clusters found by K-means (k = {k})")
    show_figure(fig, f"kmeans_k{k}.png")
    print("\nTry this next: choose a different k, or create data with a larger spread.")


def find_best_k(data, n_groups):
    """
    Plot the elbow curve to help the user choose the number of clusters.

    Parameters
    ----------
    data : pandas.DataFrame
        Data with columns 'x', 'y' and 'true_cluster'.
    n_groups : int
        True number of groups in the data.
    """
    print("\nSTEP 3: FIND A GOOD NUMBER OF CLUSTERS")
    print("In real data the number of groups is unknown. The elbow method runs "
          "K-means for\nk = 1, 2, ..., 8 and plots the inertia. The value of k "
          "after which the curve stops\nfalling steeply (the 'elbow') is a good choice.\n")
    X = data[["x", "y"]].to_numpy()
    k_values = list(range(1, 9))
    inertias = elbow_curve(X, k_values, random_state=42, use_sklearn=False)

    for k in k_values:
        print(f"  k = {k}: inertia = {inertias[k]:.1f}")
    print(f"\n  The data were generated with {n_groups} groups. Compare this value "
          "with the position\n  of the elbow in the plot.")

    plt.close("all")
    fig, _ = plot_elbow(k_values, [inertias[k] for k in k_values])
    show_figure(fig, "elbow_curve.png")


def main():
    """Display the menu and run the selected step until the user quits."""
    print("\nINTRODUCTION TO CLUSTERING WITH cluster_maker")
    print("Clustering divides data into groups of similar points without being "
          "told the\ncorrect groups in advance. Work through steps 1 to 3 in order. "
          "Press Enter at\nany prompt to accept the default shown in brackets.")

    data, n_groups = None, None
    while True:
        print("\nMENU")
        print("  1. Create a dataset")
        print("  2. Run K-means clustering")
        print("  3. Find a good number of clusters (elbow method)")
        print("  0. Quit")
        choice = input("Enter your choice: ").strip()

        if choice == "0":
            break
        if choice == "1":
            data, n_groups = create_dataset()
        elif choice in ("2", "3") and data is None:
            print("Please create a dataset first (option 1).")
        elif choice == "2":
            run_kmeans(data, n_groups)
        elif choice == "3":
            find_best_k(data, n_groups)
        else:
            print(f"'{choice}' is not an option. Please enter 0, 1, 2 or 3.")

    plt.close("all")
    print("The demonstration has ended.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        plt.close("all")
        print("\nThe demonstration was interrupted and has ended.")