###
## cluster_maker: interactive clustering demonstration
## University of Bath
## December 2026
##
## This program allows users to explore clustering by changing
## data dispersion, number of clusters, standardisation and
## K-means implementation.
##
## The program performs the following operations:
##
## 1. Generates synthetic clustered data.
## 2. Optionally standardises the features.
## 3. Applies manual or scikit-learn K-means.
## 4. Calculates inertia and silhouette scores.
## 5. Calculates the Adjusted Rand Index (ARI).
## 6. Displays the resulting clusters and centroids.
##
from __future__ import annotations

import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.preprocessing import standardise_features
from cluster_maker.algorithms import kmeans, sklearn_kmeans
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn
from sklearn.metrics import adjusted_rand_score
from cluster_maker.plotting_clustered import plot_clusters_2d

def ask_choice(prompt: str, choices: dict[str, str], default: str) -> str:
    """
    Ask the user to select an option from a list of available choices.

    The function displays the question and available options, validates
    the user's input and repeats the question if the selection is invalid.
    If the user presses Enter without entering a choice, the default
    option is selected.

    Parameters
    ----------
    prompt : str
        The question or message displayed to the user.
    choices : dict[str, str]
        Dictionary containing the available choices. Keys represent
        the user's input and values describe the corresponding options.
    default : str
        Key of the option selected when the user presses Enter.

    Returns
    -------
    str
        Key corresponding to the selected option.

    Examples
    --------
    Example interaction:
    1) How spread out should the points be?
      1. Low spread – points stay close to their centres (0.4)
      2. Medium spread (1.0)
      3. High spread – points are more scattered (1.8)
    Enter your choice: 1

    """
    while True:
        print(prompt)
        for key, description in choices.items():
            print(f"  {key}. {description}")

        answer = input("Enter your choice: ").strip() or default

        if answer in choices:
            return answer

        print("Invalid choice. Please enter one of the listed options.\n")

def main() -> None:
    """
    Run the interactive clustering demonstration.

    The function introduces the user to clustering and allows them
    to explore the cluster_maker package by making four choices:

    1. Select the dispersion of the generated observations.
    2. Choose the number of clusters for K-means.
    3. Decide whether to standardise the features.
    4. Select manual K-means or scikit-learn K-means.

    Based on these choices, the function generates 300 synthetic
    observations around three known centres, optionally standardises
    the features and applies the selected K-means implementation.

    It evaluates the clustering using three measures:
    inertia and silhouette score (internal metrics), and the
    Adjusted Rand Index (ARI), an external metric that compares
    predicted clusters with the known original cluster labels.

    Finally, it displays the number of observations assigned to
    each cluster, the evaluation results and a scatter plot showing
    the resulting clusters and their centroids.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Displays results in the terminal and produces a
        graphical visualisation.

    Examples
    --------
    Run the demonstration from the project root in a terminal:

        python demo/interactive_demo.py

    Example user choices:
        Data dispersion: 1 (Low)
        Number of clusters: 3
        Standardisation: y (Yes)
        K-means implementation: 1 (Manual K-means)

        The program displays the clustering results, evaluation
        measures and a scatter plot of the resulting clusters.
    """
   
    print("\nCLUSTERING EXPLORER")
    print("-------------------")
    print("Clustering is a way of grouping observations that are similar.")
    print("This demonstration creates 300 points around three known centres.")
    print("Try asking K-means for 2, 3 or 4 clusters to see what changes.\n")

    spread_choice = ask_choice(
        "1) How spread out should the points be?",
        {
            "1": "Low spread – points stay close to their centres (0.4)",
            "2": "Medium spread (1.0)",
            "3": "High spread – points are more scattered (1.8)",
        },
        default="2",
    )
    spread = {"1": 0.4, "2": 1.0, "3": 1.8}[spread_choice]

    k_choice = ask_choice(
        "2) How many clusters should K-means create?",
        {"2": "2 clusters", "3": "3 clusters", "4": "4 clusters"},
        default="3",
    )
    k = int(k_choice)

    standardise_choice = ask_choice(
        "3) Should the features be standardised?",
        {
            "y": "Yes – give both features zero mean and unit variance",
            "n": "No – keep the original feature scales",
        },
        default="y",
    )

    method_choice = ask_choice(
        "4) Which K-means implementation would you like to use?",
        {
            "1": "cluster_maker manual K-means",
            "2": "scikit-learn K-means",
        },
        default="1",
    )

    # Generate 300 observations around three two-dimensional centres.
    seed = define_dataframe_structure(
        [
            {"name": "x", "reps": [-5.0, 0.0, 5.0]},
            {"name": "y", "reps": [-3.0, 5.0, -3.0]},
        ]
    )
    generated = simulate_data(
        seed,
        n_points=300,
        cluster_std=spread,
        random_state=42,
    )
    true_labels = generated["true_cluster"].to_numpy()
    X = generated[["x", "y"]].to_numpy(dtype=float)

    # Standardisation changes the scale used to measure distances.
    if standardise_choice == "y":
        X = standardise_features(X)

    # Run the selected implementation of K-means.
    if method_choice == "1":
        labels, centroids = kmeans(X, k=k, random_state=42)
        method_name = "cluster_maker manual K-means"
    else:
        labels, centroids = sklearn_kmeans(X, k=k, random_state=42)
        method_name = "scikit-learn K-means"

    #External evaluation metric: Calculate the Adjusted Rand Index (ARI) to compare predicted clusters with true clusters since we know the true labels for this synthetic data.
    ari = adjusted_rand_score(true_labels, labels)
    #Internal evaluation metric 1: Calculate the inertia to measure the compactness of the clusters.
    inertia = compute_inertia(X, labels, centroids)
    #Internal evaluation metric 2: Calculate the silhouette score to assess how well-separated the clusters are.
    try:
        silhouette = silhouette_score_sklearn(X, labels)
        silhouette_text = f"{silhouette:.3f}"
    except ValueError:
        silhouette_text = "not available for this clustering result"


    print("\nRESULTS")
    print("-------")
    print(f"K-means implementation: {method_name}")
    print("Observations generated: 300")
    print("Underlying groups used to generate the data: 3")
    print(f"Number of clusters requested (k): {k}")
    print(f"Data spread (standard deviation): {spread}")
    print(f"Features standardised: {'yes' if standardise_choice == 'y' else 'no'}")
    print("\nNumber of observations assigned to each cluster:")
    for cluster_id in sorted(set(labels)):
        cluster_size = int((labels == cluster_id).sum())
        print(f"  Cluster {cluster_id}: {cluster_size}")

    print(f"\nInertia: {inertia:.2f}")
    print("  Inertia measures the total squared distance from points to their centroids.")
    print("  Lower values mean points are closer to their assigned centroids.")
    print(f"Silhouette score: {silhouette_text}")
    print("  A score closer to 1 generally indicates better-separated clusters.")
    print(f"Adjusted Rand Index (ARI): {ari:.3f}")
    print("  ARI compares the predicted clusters with the original groups.")
    print("  A score closer to 1 indicates better agreement.")

    print("\nThe plot shows the assigned clusters and their centroids.")
    if standardise_choice == "y":
        print("The plot axes show standardised feature values.")
    else:
        print("The plot axes show the original feature values.")

    plot_clusters_2d(
        X,
        labels,
        centroids=centroids,
        title=f"{method_name}: k={k}, spread={spread}",
    )
    plt.show()


if __name__ == "__main__":
    main()