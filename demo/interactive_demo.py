"""A beginner-friendly, terminal-based tour of cluster_maker."""

from __future__ import annotations

import matplotlib.pyplot as plt

from cluster_maker.algorithms import kmeans, sklearn_kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn
from cluster_maker.plotting_clustered import plot_clusters_2d
from cluster_maker.preprocessing import select_features, standardise_features


def ask_choice(question: str, choices: dict[str, str], default: str) -> str:
    """Prompt until a listed choice is entered; Enter selects the default."""
    options = ", ".join(f"{key} = {label}" for key, label in choices.items())
    while True:
        answer = input(f"{question} ({options}) [default {default}]: ").strip()
        if not answer:
            return default
        if answer in choices:
            return answer
        print("Please enter one of the listed choices.")


def main() -> None:
    print("\nWelcome to the cluster_maker exploration!\n")
    print(
        "Clustering groups nearby points. You'll create three groups of points, "
        "then choose how an algorithm tries to find them.\n"
    )

    spread_choices = {"1": "tight (0.4)", "2": "medium (1.2)", "3": "wide (2.4)"}
    spread_values = {"1": 0.4, "2": 1.2, "3": 2.4}
    spread_choice = ask_choice(
        "How spread out should each group be?", spread_choices, default="2"
    )
    cluster_std = spread_values[spread_choice]

    k_choice = ask_choice(
        "How many clusters should K-means look for?",
        {"2": "2 clusters", "3": "3 clusters", "4": "4 clusters"},
        default="3",
    )
    k = int(k_choice)
    if k < 3:
        print("With fewer than 3 clusters, some of the three generated groups may be merged.")
    elif k > 3:
        print("With more than 3 clusters, a generated group may be split into smaller parts.")

    algorithm_choice = ask_choice(
        "Which K-means implementation should we use?",
        {"1": "cluster_maker manual K-means", "2": "scikit-learn K-means"},
        default="1",
    )
    standardise_choice = ask_choice(
        "Standardise x and y before clustering?",
        {"y": "yes", "n": "no"},
        default="n",
    )

    # Build a small, reproducible two-dimensional dataset with three sources.
    centres = define_dataframe_structure(
        [
            {"name": "x", "reps": [-4.0, 0.0, 4.0]},
            {"name": "y", "reps": [0.0, 4.0, 0.0]},
        ]
    )
    data = simulate_data(
        centres, n_points=240, cluster_std=cluster_std, random_state=42
    )

    # Select only the two measured features. The true_cluster column is kept
    # aside as a reference so students can compare the answer with the source.
    X_df = select_features(data, ["x", "y"])
    X = X_df.to_numpy(dtype=float)
    if standardise_choice == "y":
        X = standardise_features(X)
        space_description = "standardised coordinates"
    else:
        space_description = "original coordinates"

    if algorithm_choice == "1":
        labels, centroids_found = kmeans(X, k=k, random_state=42)
        algorithm_name = "manual K-means"
    else:
        labels, centroids_found = sklearn_kmeans(X, k=k, random_state=42)
        algorithm_name = "scikit-learn K-means"

    inertia = compute_inertia(X, labels, centroids_found)
    try:
        silhouette = silhouette_score_sklearn(X, labels)
        silhouette_text = f"{silhouette:.3f}"
    except ValueError:
        silhouette_text = "not defined for this result"

    cluster_sizes = [int((labels == cluster_id).sum()) for cluster_id in range(k)]
    print("\nYour run")
    print(f"- Data spread: {spread_choices[spread_choice]}")
    print(f"- Requested clusters: {k}")
    print(f"- Algorithm: {algorithm_name}")
    print(f"- Coordinates: {space_description}")
    print(f"- Points assigned to each cluster: {cluster_sizes}")
    print(f"- Inertia (within-cluster squared distances): {inertia:.2f}")
    print(f"- Silhouette score (closer to 1 often means clearer groups): {silhouette_text}")
    print("\nCompare the generated groups with the groups found by K-means in the plots.")

    # Use the package plotting helper for both the known generating groups and
    # the clusters found from the user's selected settings.
    true_fig, _ = plot_clusters_2d(
        X,
        data["true_cluster"].to_numpy(),
        title="Generated groups (known source)",
    )
    found_fig, _ = plot_clusters_2d(
        X,
        labels,
        centroids=centroids_found,
        title=f"Groups found by {algorithm_name} (k={k})",
    )
    true_fig.suptitle("Reference: where each point was generated", fontsize=10)
    found_fig.suptitle("Your clustering result", fontsize=10)
    plt.show()


if __name__ == "__main__":
    main()
