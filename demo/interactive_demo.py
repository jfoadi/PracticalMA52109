###
## cluster_maker: interactive demonstration
## Hannah Cossins - University of Bath
## December 2026
##
## A menu-driven introduction to clustering for students with no previous
## knowledge of it. Users create their own dataset, choose how to cluster it,
## and see the consequences of their choices in printed results and plots.
##
## Uses the cluster_maker modules: dataframe_builder, data_analyser,
## preprocessing, algorithms, evaluation and plotting_clustered.
##
## Run from the project root:   python demo/interactive_demo.py
###

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.data_analyser import calculate_descriptive_statistics
from cluster_maker.preprocessing import standardise_features
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn, elbow_curve
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow

OUTPUT_DIR = os.path.join("demo_output", "interactive")
SPREADS: Dict[str, float] = {"1": 0.6, "2": 1.5, "3": 3.0}
SPREAD_NAMES: Dict[str, str] = {"1": "tight", "2": "medium", "3": "loose"}

# ---------------------------------------------------------------------------
# Input helpers: keep asking until the user gives a valid answer
# ---------------------------------------------------------------------------

def ask_int(prompt: str, low: int, high: int, default: int) -> int:
    """
    Ask for a whole number between low and high (inclusive).

    Pressing Enter accepts the default. Invalid answers are explained
    and the question is asked again.
    """
    while True:
        answer = input(f"{prompt} [{low}-{high}, Enter = {default}]: ").strip()
        if answer == "":
            return default
        if not answer.lstrip("-").isdigit():
            print(f"  Please type a whole number between {low} and {high}.")
            continue
        value = int(answer)
        if low <= value <= high:
            return value
        print(f"  {value} is out of range: please choose between {low} and {high}.")

def ask_choice(prompt: str, options: Dict[str, str], default: str) -> str:
    """
    Ask the user to pick one of the given options by its key.

    Parameters
    ----------
    prompt : str
        The question to show.
    options : dict
        Maps each valid key (e.g. "1") to a short description.
    default : str
        Key returned when the user presses Enter.
    """
    for key, text in options.items():
        print(f"  {key}) {text}")
    while True:
        answer = input(f"{prompt} [Enter = {default}]: ").strip()
        if answer == "":
            return default
        if answer in options:
            return answer
        print(f"  Please type one of: {', '.join(options)}.")

def save_figure(fig: plt.Figure, filename: str) -> str:
    """Save a figure into OUTPUT_DIR, close it, and return the file path."""
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

def explain(text: str) -> None:
    """Print a short plain-English explanation, set off from the results."""
    print(f"\n  > {text}")


# ---------------------------------------------------------------------------
# The three activities
# ---------------------------------------------------------------------------

def make_dataset() -> pd.DataFrame:
    """
    Let the user design a dataset: how many groups, how spread out, how many points.

    Uses dataframe_builder (to create the data) and data_analyser (to summarise it).
    """
    print("\n--- Step 1: create a dataset ---")
    explain("We will invent some 2D data made of separate groups, so we know the "
            "right answer and can check whether clustering finds it.")

    n_groups = ask_int("How many groups should the data have?", 2, 6, 3)
    spread_key = ask_choice("How spread out should each group be?",
                            {k: f"{SPREAD_NAMES[k]} (spread {v})" for k, v in SPREADS.items()},
                            "2")
    n_points = ask_int("How many points in total?", 30, 1000, 300)

    # Place the group centres evenly around a circle so they start out separate
    angles = np.linspace(0, 2 * np.pi, n_groups, endpoint=False)
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": list(8 * np.cos(angles))},
        {"name": "y", "reps": list(8 * np.sin(angles))},
    ])
    data = simulate_data(seed_df, n_points=n_points,
                         cluster_std=SPREADS[spread_key], random_state=0)

    print(f"\nCreated {len(data)} points in {n_groups} {SPREAD_NAMES[spread_key]} groups.")
    print("Summary of the two features:")
    print(calculate_descriptive_statistics(data[["x", "y"]]).round(2).to_string())

    X = data[["x", "y"]].to_numpy(dtype=float)
    fig, _ = plot_clusters_2d(X, data["true_cluster"].to_numpy(),
                              title=f"Your dataset: the {n_groups} true groups")
    print(f"\nPlot of the true groups saved to {save_figure(fig, 'step1_true_groups.png')}")
    explain("Open the plot: each colour is one of the groups you asked for. "
            "Clustering will try to find these groups WITHOUT being told the colours.")
    return data

def run_kmeans(data: pd.DataFrame) -> None:
    """
    Let the user choose k and whether to standardise, then cluster and evaluate.

    Uses preprocessing, algorithms, evaluation and plotting_clustered.
    """
    print("\n--- Step 2: cluster the data with k-means ---")
    explain("k-means splits the data into k groups. It places k centres, gives each "
            "point to its nearest centre, moves each centre to the middle of its "
            "points, and repeats until nothing changes.")

    true_k = data["true_cluster"].nunique()
    k = ask_int("How many clusters (k) should k-means look for?", 1, 10, true_k)
    std_key = ask_choice("Standardise the features first (rescale each to mean 0, spread 1)?",
                         {"1": "yes", "2": "no"}, "1")

    X = data[["x", "y"]].to_numpy(dtype=float)
    if std_key == "1":
        X = standardise_features(X)

    labels, centroids = kmeans(X, k=k, random_state=42)
    inertia = compute_inertia(X, labels, centroids)
    try:
        silhouette: Optional[float] = silhouette_score_sklearn(X, labels)
    except ValueError:
        silhouette = None

    print(f"\nResults for k = {k}:")
    print(f"  Points per cluster: {', '.join(str(n) for n in np.bincount(labels, minlength=k))}")
    print(f"  Inertia:          {inertia:.2f}   (lower = points closer to their centre)")
    if silhouette is None:
        print("  Silhouette score: not defined for a single cluster")
    else:
        print(f"  Silhouette score: {silhouette:.3f}   (from -1 to 1; higher = better separated)")

    fig, _ = plot_clusters_2d(X, labels, centroids=centroids,
                              title=f"k-means with k = {k}")
    print(f"\nCluster plot saved to {save_figure(fig, f'step2_kmeans_k{k}.png')}")

    if std_key == "2":
        explain("You skipped standardising, so inertia is in the original units and "
                "can't be compared with runs that were standardised.")
    if k < true_k:
        explain(f"You asked for fewer clusters than the {true_k} real groups, so k-means "
                "had to merge some groups together. Compare with the step 1 plot.")
    elif k > true_k:
        explain(f"You asked for more clusters than the {true_k} real groups, so k-means "
                "split real groups into pieces. Inertia still went down: that is why "
                "inertia alone cannot tell you the right k.")
    else:
        explain("You chose the true number of groups. Compare the plot with step 1: "
                "has k-means recovered them? (The colours may be numbered differently.)")

def find_best_k(data: pd.DataFrame) -> None:
    """
    Compare k = 1..8 with the elbow method and silhouette scores.

    Uses preprocessing, algorithms, evaluation and plotting_clustered.
    """
    print("\n--- Step 3: let the data suggest the best k ---")
    explain("In real data we don't know the number of groups. Two common guides: "
            "the ELBOW (where inertia stops falling steeply) and the SILHOUETTE "
            "score (highest = clearest clusters).")

    X = standardise_features(data[["x", "y"]].to_numpy(dtype=float))
    k_values = list(range(1, 9))
    inertias = elbow_curve(X, k_values, random_state=42, use_sklearn=False)

    print(f"\n{'k':>3}  {'Inertia':>10}  {'Silhouette':>10}")
    print("-" * 27)
    silhouettes: Dict[int, float] = {}
    for k in k_values:
        if k >= 2:
            labels, _ = kmeans(X, k=k, random_state=42)
            silhouettes[k] = silhouette_score_sklearn(X, labels)
            sil_text = f"{silhouettes[k]:>10.3f}"
        else:
            sil_text = f"{'n/a':>10}"
        print(f"{k:>3}  {inertias[k]:>10.2f}  {sil_text}")

    best_k = max(silhouettes, key=silhouettes.get)
    fig, _ = plot_elbow(k_values, [inertias[k] for k in k_values],
                        title="Elbow curve: inertia for each k")
    print(f"\nElbow plot saved to {save_figure(fig, 'step3_elbow.png')}")
    print(f"Highest silhouette score: k = {best_k}. "
          f"(Your dataset really has {data['true_cluster'].nunique()} groups.)")
    explain("Try making the groups 'loose' in step 1 and running this again: when "
            "groups overlap, the elbow and silhouette become much less clear.")

# ---------------------------------------------------------------------------
# Main menu
# ---------------------------------------------------------------------------

def main() -> None:
    """Show the welcome message and run the main menu until the user quits."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 64)
    print(" Welcome to the cluster_maker interactive demo")
    print("=" * 64)
    print("Clustering means finding groups of similar points in data, without\n"
          "being told what the groups are. In this demo you will:\n"
          "  1. create a dataset with groups you choose,\n"
          "  2. cluster it with k-means and see how your choices change the result,\n"
          "  3. let the data suggest how many groups there are.\n"
          f"All plots are saved in '{OUTPUT_DIR}/' for you to open.")

    data: Optional[pd.DataFrame] = None
    menu = {
        "1": "Create a dataset",
        "2": "Cluster it with k-means",
        "3": "Find the best number of clusters",
        "4": "Quit",
    }
    while True:
        print("\nMain menu:")
        choice = ask_choice("Choose an option", menu, "1" if data is None else "2")
        if choice == "4":
            print("\nThanks for exploring clustering. Goodbye!")
            break
        if choice == "1":
            data = make_dataset()
        elif data is None:
            print("  Please create a dataset first (option 1).")
        elif choice == "2":
            run_kmeans(data)
        else:
            find_best_k(data)

if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n\nDemo stopped. Goodbye!")