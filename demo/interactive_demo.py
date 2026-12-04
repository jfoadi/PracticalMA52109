"""Interactive introduction to clustering with cluster_maker.

Run from the project root with:
    python demo/interactive_demo.py

Students can choose synthetic or example data, the number of clusters,
whether to standardise the features, and which K-means implementation to use.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from cluster_maker.algorithms import kmeans, sklearn_kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn
from cluster_maker.plotting_clustered import plot_clusters_2d
from cluster_maker.preprocessing import standardise_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ask_choice(prompt: str, choices: dict[str, str], default: str) -> str:
    """Ask for one of the listed choices, allowing the displayed default."""
    options = "/".join(choices)
    while True:
        answer = input(f"{prompt} [{options}] (default {default}): ").strip()
        if not answer:
            answer = default
        if answer in choices:
            return answer
        print(f"Please enter one of: {', '.join(choices)}.")


def ask_integer(prompt: str, minimum: int, maximum: int, default: int) -> int:
    """Ask for an integer in a range."""
    while True:
        answer = input(f"{prompt} ({minimum}–{maximum}, default {default}): ").strip()
        if not answer:
            return default
        try:
            value = int(answer)
        except ValueError:
            print("Please enter a whole number.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"Choose a number from {minimum} to {maximum}.")


def make_synthetic_data(spread: float) -> pd.DataFrame:
    """Use cluster_maker's data builder to make three visible point groups."""
    centres = define_dataframe_structure(
        [
            {"name": "x", "reps": [-5.0, 0.0, 5.0]},
            {"name": "y", "reps": [-3.0, 5.0, -2.0]},
        ]
    )
    return simulate_data(
        centres,
        n_points=240,
        cluster_std=spread,
        random_state=42,
    )


def main() -> None:
    print("\nWelcome to the cluster_maker exploration!")
    print("Clustering groups observations by how similar their feature values are.")
    print("Try changing one choice and observe how the plot and scores change.\n")

    data_choice = ask_choice(
        "Choose data: 1 = generated groups, 2 = example CSV",
        {"1": "generated groups", "2": "example CSV"},
        "1",
    )

    if data_choice == "1":
        spread_choice = ask_choice(
            "Choose how spread out the generated groups are: 1 = tight, 2 = medium, 3 = broad",
            {"1": "tight", "2": "medium", "3": "broad"},
            "2",
        )
        spread = {"1": 0.45, "2": 1.2, "3": 2.4}[spread_choice]
        data = make_synthetic_data(spread)
        feature_cols = ["x", "y"]
        print(f"Generated 240 observations with spread {spread:g}.")
    else:
        data_path = PROJECT_ROOT / "data" / "demo_data.csv"
        data = pd.read_csv(data_path)
        feature_cols = ["X1", "X2"]
        print(f"Loaded {data_path.name}; showing features X1 and X2.")

    k = ask_integer("How many clusters should K-means find?", 2, 8, 3)
    standardise = ask_choice(
        "Standardise each feature first? (useful when scales differ)",
        {"y": "yes", "n": "no"},
        "y",
    ) == "y"
    algorithm_choice = ask_choice(
        "Choose implementation: 1 = K-means taught in this package, 2 = scikit-learn K-means",
        {"1": "package K-means", "2": "scikit-learn K-means"},
        "2",
    )

    X = data[feature_cols].to_numpy(dtype=float)
    if standardise:
        X = standardise_features(X)

    algorithm = kmeans if algorithm_choice == "1" else sklearn_kmeans
    labels, centroids = algorithm(X, k=k, random_state=42)
    inertia = compute_inertia(X, labels, centroids)

    print("\nResults")
    print(f"Algorithm: {'package K-means' if algorithm_choice == '1' else 'scikit-learn K-means'}")
    print(f"Clusters requested: {k}")
    print(f"Inertia: {inertia:.2f} (lower means points are closer to their assigned centre).")
    try:
        score = silhouette_score_sklearn(X, labels)
        print(f"Silhouette score: {score:.2f} (closer to 1 generally means better-separated groups).")
    except ValueError:
        print("Silhouette score is unavailable for this clustering.")

    print("\nOpening the plot. Each colour is a cluster; the large markers are its centres.")
    fig, _ = plot_clusters_2d(
        X,
        labels,
        centroids=centroids,
        title="Your clustering choices",
    )
    # On-screen display is the main output; close the figure when finished.
    import matplotlib.pyplot as plt

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

