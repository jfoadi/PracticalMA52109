###
## cluster_maker: interactive demonstration
##
## An interative introduction to clustering for first-year undergraduate students with no previous knowledge of the topic. 
##
## The user can:
##   1. Generate their own 2D dataset (number of groups, spread, size)
##   2. Inspect summary statistics of the data
##   3. Run K-means with a chosen k and see the result
##   4. Use the elbow method to choose a sensible k
##   5. Compare the "true" groups with the groups K-means found
##
## Plots are saved to a separate folder to prevent the program from freezing during execution.
##
## Modules of cluster_maker used: dataframe_builder, data_analyser,
## preprocessing, algorithms, evaluation, plotting_clustered.

from __future__ import annotations

import os
import subprocess
import sys
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.data_analyser import calculate_descriptive_statistics
from cluster_maker.preprocessing import standardise_features
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn, elbow_curve
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow

OUTPUT_DIR = os.path.join("demo_output", "interactive")
RANDOM_STATE = 42

# Centres picked to be far enough apart that plots do not look messy
CENTRE_POOL = [(0.0, 0.0), (8.0, 8.0), (-8.0, 8.0), (8.0, -8.0), (-8.0, -8.0), (0.0, 12.0)]

# Input helpers

def ask_int(prompt: str, low: int, high: int) -> int:
    # Ask repeatedly until the user enters an integer in [low, high].
    while True:
        answer = input(f"{prompt} [{low}-{high}]: ").strip()
        try:
            value = int(answer)
        except ValueError:
            print(f"  '{answer}' is not a whole number. Please try again.")
            continue
        if low <= value <= high:
            return value
        print(f"  Please enter a number between {low} and {high}.")


def ask_float(prompt: str, low: float, high: float) -> float:
    # Ask repeatedly until the user enters a number in [low, high].
    while True:
        answer = input(f"{prompt} [{low}-{high}]: ").strip()
        try:
            value = float(answer)
        except ValueError:
            print(f"  '{answer}' is not a number. Please try again.")
            continue
        if low <= value <= high:
            return value
        print(f"  Please enter a number between {low} and {high}.")


def pause() -> None:
    # Wait for the user before returning to the menu.
    input("\nPress Enter to return to the menu...")


def save_figure(fig: plt.Figure, filename: str) -> None:
    # Save a figure into OUTPUT_DIR, close it, and open it in a pop-up viewer.

    # The image is opened with the operating system's default viewer, so the
    # demo keeps running while the plot is on screen.

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  -> Plot saved to: {path}")
    try:
        if sys.platform.startswith("win"):
            os.startfile(os.path.abspath(path))          # Windows
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])              # macOS
        else:
            subprocess.Popen(["xdg-open", path])          # Linux
    except (OSError, AttributeError):
        print("  (Could not open the plot automatically - please open the file above.)")


# Menu actions

def generate_data() -> pd.DataFrame:
    # Let the user design a 2D dataset and simulate it with dataframe_builder.
    print("\n--- Step 1: Create a dataset ---")
    print("We will create points scattered around a few 'centres'.")
    print("Each centre produces one natural group (cluster) of points.")
    n_groups = ask_int("How many groups should the data contain?", 2, len(CENTRE_POOL))
    spread = ask_float("How spread out should each group be? (small = tight groups)", 0.5, 6.0)
    n_points = ask_int("How many points in total?", 50, 1000)

    centres = CENTRE_POOL[:n_groups]
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [c[0] for c in centres]},
        {"name": "y", "reps": [c[1] for c in centres]},
    ])
    data = simulate_data(seed_df, n_points=n_points, cluster_std=spread,
                         random_state=RANDOM_STATE)

    print(f"\nCreated {len(data)} points in {n_groups} groups (spread = {spread}).")
    if spread > 4:
        print("Tip: with a large spread the groups overlap, so they are harder to separate.")

    # Show the raw data, coloured by the group each point really came from
    X = data[["x", "y"]].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(X[:, 0], X[:, 1], c=data["true_cluster"], cmap="tab10", s=15)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Your data: the {n_groups} true groups")
    fig.tight_layout()
    save_figure(fig, "1_true_groups.png")
    return data


def show_statistics(data: pd.DataFrame) -> None:
    # Print descriptive statistics using data_analyser.
    print("\n--- Summary statistics of the coordinates ---")
    print("(mean = centre of the data, std = how spread out it is)\n")
    stats = calculate_descriptive_statistics(data[["x", "y"]])
    print(stats.round(3).to_string())


def run_kmeans(data: pd.DataFrame) -> None:
    # Run K-means with a user-chosen k, then report and plot the result.
    print("\n--- Run K-means ---")
    print("K-means splits the data into k groups. It repeatedly:")
    print("  1) assigns every point to its nearest centre, then")
    print("  2) moves each centre to the average of its points,")
    print("until the centres stop moving.")
    print("Note: K-means does NOT know the true groups - it must find them.")
    k = ask_int("Choose k, the number of groups K-means should look for", 2, 8)
    standardise = input("Standardise the data first? (y/n): ").strip().lower() == "y"

    X = data[["x", "y"]].to_numpy()
    if standardise:
        X = standardise_features(X)
        print("  Data standardised: each coordinate now has mean 0 and std 1.")

    labels, centroids = kmeans(X, k=k, random_state=RANDOM_STATE)
    inertia = compute_inertia(X, labels, centroids)
    silhouette = silhouette_score_sklearn(X, labels)

    print(f"\nResults for k = {k}:")
    print(f"  Inertia    = {inertia:.2f}  (total squared distance to centres; lower = tighter)")
    print(f"  Silhouette = {silhouette:.3f} (from -1 to 1; closer to 1 = better separated)")
    print("  Points per group:", np.bincount(labels).tolist())

    true_k = data["true_cluster"].nunique()
    if k == true_k:
        print(f"  You chose the true number of groups ({true_k}). Compare the two plots!")
    elif k < true_k:
        print(f"  k is smaller than the true number of groups ({true_k}): some groups get merged.")
    else:
        print(f"  k is larger than the true number of groups ({true_k}): some groups get split.")

    fig, _ = plot_clusters_2d(X, labels, centroids=centroids,
                              title=f"K-means result with k = {k}")
    save_figure(fig, f"2_kmeans_k{k}.png")


def elbow_method(data: pd.DataFrame) -> None:
    # Show how inertia changes with k (elbow method).
    print("\n--- How do we choose k? The elbow method ---")
    print("We run K-means for k = 1 ... 8 and record the inertia each time.")
    print("Inertia always goes down as k grows, so we look for the 'elbow':")
    print("the value of k after which adding groups stops helping much.")

    X = data[["x", "y"]].to_numpy()
    k_values = list(range(1, 9))
    inertias = elbow_curve(X, k_values=k_values, random_state=RANDOM_STATE)

    print("\n  k   inertia")
    for k in k_values:
        print(f"  {k:<3d} {inertias[k]:10.1f}")

    fig, _ = plot_elbow(k_values, [inertias[k] for k in k_values],
                        title="Elbow curve: look for the bend")
    save_figure(fig, "3_elbow_curve.png")
    print(f"\n  The true number of groups is {data['true_cluster'].nunique()}."
          " Is that where the bend is?")


# Main

def main() -> None:
    #Run the interactive menu.
    print("=" * 60)
    print(" Welcome to the cluster_maker interactive demo!")
    print("=" * 60)
    print("Clustering means finding groups of similar points in data,")
    print("without being told in advance what the groups are.")
    print(f"All plots will be saved in the folder '{OUTPUT_DIR}'.")

    data: Optional[pd.DataFrame] = generate_data()

    while True:
        print("\n" + "-" * 60)
        print(" MENU")
        print("  1. Create a new dataset")
        print("  2. Show summary statistics")
        print("  3. Run K-means with a k of your choice")
        print("  4. Use the elbow method to choose k")
        print("  0. Quit")
        choice = input("Enter your choice: ").strip()

        if choice == "1":
            data = generate_data()
        elif choice == "2":
            show_statistics(data)
        elif choice == "3":
            run_kmeans(data)
        elif choice == "4":
            elbow_method(data)
        elif choice == "0":
            print("\nThanks for exploring clustering - goodbye!")
            break
        else:
            print("  Please enter 0, 1, 2, 3 or 4.")
            continue
        pause()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n\nDemo stopped by the user. Goodbye!")