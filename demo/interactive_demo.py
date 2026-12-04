###
## cluster_maker: interactive demo for first-year students
## MA52109 Practical - University of Bath
## December 2026
## This file was generated with the help of Claude (Anthropic) in line with University of Bath's
## open lane assessment AI usage guidelines and then edited by me (Aniket Gharpure).
##
## This program is a step-by-step, text-based introduction to clustering
## for students who have never met the idea before. At each step the user
## makes a choice, and the program shows what happens because of it.
##
## The program performs the following operations:
##
## 1. Explains, in plain words, what clustering is.
## 2. Lets the user choose a dataset: either simulated 2D data, where the
##    user decides how many groups there are and how spread out they are,
##    or two columns of the real file data/demo_data.csv.
## 3. Prints simple summary statistics of the chosen data.
## 4. Lets the user decide whether to standardise the features.
## 5. Lets the user choose the number of clusters k and the K-means version
##    (the package's own implementation or the scikit-learn one).
## 6. Plots the clusters found (and, for simulated data, the true groups),
##    and reports the inertia and silhouette score with an explanation.
## 7. Optionally draws an elbow curve to help choose a good k.
## 8. Lets the user try again with different choices.
##
## Modules of cluster_maker used: dataframe_builder, data_analyser,
## preprocessing, algorithms, evaluation and plotting_clustered.
##
## Run from the project root with:
##      python demo/interactive_demo.py
## Press Enter at any question to accept the default value shown in [ ].
###

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.data_analyser import calculate_descriptive_statistics
from cluster_maker.preprocessing import select_features, standardise_features
from cluster_maker.algorithms import kmeans, sklearn_kmeans
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn, elbow_curve
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow


DEMO_DATA_PATH = "data/demo_data.csv"
RANDOM_STATE = 42

# Possible centres for simulated groups (one row per group, up to 6 groups)
CENTRES = [(0.0, 0.0), (6.0, 6.0), (-6.0, 6.0), (6.0, -6.0), (-6.0, -6.0), (0.0, 9.0)]


def ask(prompt, default):
    """Read a line from the user; return the default on Enter or end of input."""
    try:
        answer = input(f"{prompt} [{default}]: ").strip()
    except EOFError:
        # No more input available (e.g. input piped from a file): use default
        answer = ""
        print()
    return answer if answer else str(default)


def ask_int(prompt, default, low, high):
    """Ask for a whole number between low and high (inclusive), until valid."""
    while True:
        answer = ask(f"{prompt} ({low}-{high})", default)
        try:
            value = int(answer)
        except ValueError:
            print(f"  '{answer}' is not a whole number. Please try again.")
            continue
        if low <= value <= high:
            return value
        print(f"  Please enter a number between {low} and {high}.")


def ask_float(prompt, default, low, high):
    """Ask for a decimal number between low and high (inclusive), until valid."""
    while True:
        answer = ask(f"{prompt} ({low}-{high})", default)
        try:
            value = float(answer)
        except ValueError:
            print(f"  '{answer}' is not a number. Please try again.")
            continue
        if low <= value <= high:
            return value
        print(f"  Please enter a number between {low} and {high}.")


def ask_yes_no(prompt, default):
    """Ask a yes/no question, until the answer is y or n."""
    while True:
        answer = ask(f"{prompt} (y/n)", default).lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  Please answer y or n.")


def ask_choice(prompt, options, default):
    """Ask the user to pick one of a list of options, by its number."""
    for i, option in enumerate(options, start=1):
        print(f"  {i}. {option}")
    index = ask_int(prompt, default, 1, len(options))
    return index - 1


def banner(title):
    """Print a section title."""
    print("\n#########")
    print(f"###### {title} ######")
    print("#########\n")


def choose_data():
    """
    Let the user choose a dataset.

    Returns
    -------
    df : pandas.DataFrame with the two feature columns (and 'true_cluster'
         for simulated data)
    feature_cols : list of the two feature column names
    true_labels : ndarray of true group labels, or None for real data
    """
    banner("Step 1: choose your data")
    choice = ask_choice("Which data would you like to explore?",
                        ["Simulated data (you decide the true groups)",
                         f"Real data from {DEMO_DATA_PATH}"], 1)

    if choice == 0:
        print("\nThe computer will create points around a few 'centres'.")
        print("You know the true groups, so you can check if K-means finds them.")
        n_groups = ask_int("How many true groups", 3, 2, len(CENTRES))
        spread = ask_float("How spread out is each group (standard deviation)", 1.5, 0.1, 6.0)
        n_points = ask_int("How many points in total", 300, 20, 2000)

        # Build the table of centres, then simulate points around them
        centres = CENTRES[:n_groups]
        seed_df = define_dataframe_structure([
            {"name": "x", "reps": [c[0] for c in centres]},
            {"name": "y", "reps": [c[1] for c in centres]},
        ])
        df = simulate_data(seed_df, n_points=n_points, cluster_std=spread,
                           random_state=RANDOM_STATE)
        return df, ["x", "y"], df["true_cluster"].to_numpy()

    # Real data: let the user pick which two columns to look at
    try:
        df = pd.read_csv(DEMO_DATA_PATH)
    except FileNotFoundError:
        print(f"\nCould not find {DEMO_DATA_PATH}. Run this program from the project root.")
        print("Using simulated data instead.")
        seed_df = define_dataframe_structure([
            {"name": "x", "reps": [c[0] for c in CENTRES[:3]]},
            {"name": "y", "reps": [c[1] for c in CENTRES[:3]]},
        ])
        df = simulate_data(seed_df, n_points=300, cluster_std=1.5, random_state=RANDOM_STATE)
        return df, ["x", "y"], df["true_cluster"].to_numpy()

    columns = list(df.columns)
    print(f"\nThe file has {len(df)} rows and the columns {columns}.")
    print("A picture is 2D, so choose two columns to cluster.")
    first = ask_choice("First column", columns, 1)
    second_options = [c for c in columns if c != columns[first]]
    second = ask_choice("Second column", second_options, 1)
    return df, [columns[first], second_options[second]], None


def show_statistics(df, feature_cols):
    """Print simple summary statistics of the chosen features."""
    banner("Step 2: look at the data")
    stats = calculate_descriptive_statistics(df[feature_cols])
    print("Summary of each feature (mean = average, std = how spread out):\n")
    print(stats.round(3))


def run_once():
    """Run one complete pass of the demonstration."""
    df, feature_cols, true_labels = choose_data()
    show_statistics(df, feature_cols)

    # Select the two features as a NumPy array
    X = select_features(df, feature_cols).to_numpy(dtype=float)

    banner("Step 3: standardise?")
    print("Standardising rescales each feature to mean 0 and standard deviation 1.")
    print("Without it, a feature measured in big numbers can dominate the distances.")
    if ask_yes_no("Standardise the features", "y"):
        X = standardise_features(X)
        axis_note = " (standardised)"
    else:
        axis_note = ""

    banner("Step 4: run K-means")
    print("K-means splits the points into k clusters. Each point joins the cluster")
    print("with the nearest centre (centroid); the centroids then move to the")
    print("middle of their points, and this repeats until nothing changes.")
    max_k = min(10, X.shape[0])
    k = ask_int("How many clusters k", 3, 1, max_k)
    algorithm = ask_choice("Which K-means version?",
                           ["cluster_maker's own K-means (one random start)",
                            "scikit-learn K-means (best of 10 random starts)"], 1)
    if algorithm == 0:
        labels, centroids = kmeans(X, k=k, random_state=RANDOM_STATE)
    else:
        labels, centroids = sklearn_kmeans(X, k=k, random_state=RANDOM_STATE)

    # Evaluate the clustering
    inertia = compute_inertia(X, labels, centroids)
    print(f"\nCluster sizes: {np.bincount(labels, minlength=k).tolist()}")
    print(f"Inertia = {inertia:.2f}")
    print("  (sum of squared distances from each point to its centroid:")
    print("   smaller means tighter clusters, but it always falls as k grows)")
    try:
        silhouette = silhouette_score_sklearn(X, labels)
        print(f"Silhouette score = {silhouette:.3f}")
        print("  (between -1 and 1: close to 1 means clear, well separated clusters,")
        print("   close to 0 means the clusters overlap)")
    except ValueError:
        print("Silhouette score: not defined for a single cluster.")

    # Plot the clusters found, and the true groups if we know them
    fig, ax = plot_clusters_2d(X, labels, centroids=centroids,
                               title=f"K-means result with k = {k}")
    ax.set_xlabel(feature_cols[0] + axis_note)
    ax.set_ylabel(feature_cols[1] + axis_note)
    if true_labels is not None:
        fig_true, ax_true = plot_clusters_2d(X, true_labels, title="True groups (for comparison)")
        ax_true.set_xlabel(feature_cols[0] + axis_note)
        ax_true.set_ylabel(feature_cols[1] + axis_note)
        print(f"\nThe data really has {len(np.unique(true_labels))} groups; you asked for k = {k}.")
        print("Compare the shapes of the groups, not the colours: cluster numbers")
        print("are arbitrary, so the same group can get a different colour.")
    print("Close the plot window(s) to continue.")
    plt.show()

    banner("Step 5: how do we choose k?")
    print("The elbow curve shows the inertia for k = 1, 2, ... . The best k is")
    print("usually at the 'elbow', where adding clusters stops helping much.")
    if ask_yes_no("Draw the elbow curve", "y"):
        k_values = list(range(1, max_k + 1))
        inertias = elbow_curve(X, k_values, random_state=RANDOM_STATE,
                               use_sklearn=(algorithm == 1))
        fig_elbow, ax_elbow = plot_elbow(k_values, [inertias[kv] for kv in k_values],
                                         title="Elbow curve: inertia against k")
        ax_elbow.axvline(k, color="red", linestyle="--", label=f"Your choice, k = {k}")
        ax_elbow.legend()
        print("Close the plot window to continue.")
        plt.show()


if __name__ == "__main__":
    banner("Welcome to the cluster_maker clustering demo")
    print("Clustering means letting the computer sort points into groups")
    print("('clusters') of similar points, without being told the answers.")
    print("You will make choices at each step and see what difference they make.")
    print("Press Enter to accept the default shown in [ ].")

    while True:
        run_once()
        if not ask_yes_no("\nTry again with different choices", "n"):
            break

    print("\nThanks for exploring clustering with cluster_maker!")
