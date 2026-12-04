"""
Interactive clustering playground for first-year students.

Run from the project root:
    python demo/interactive_demo.py

The program guides the user through making a dataset, looking at it,
clustering it with K-means and judging the result. No previous knowledge of
clustering is assumed. Every plot is saved to demo_output/interactive_demo/.

Modules of cluster_maker used: dataframe_builder, data_analyser,
preprocessing, algorithms, evaluation, plotting_clustered, data_exporter.
"""

import os
import sys
import warnings

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.exceptions import ConvergenceWarning
    from cluster_maker import (
        define_dataframe_structure,
        simulate_data,
        calculate_descriptive_statistics,
        calculate_correlation,
        select_features,
        standardise_features,
        kmeans,
        sklearn_kmeans,
        compute_inertia,
        silhouette_score_sklearn,
        elbow_curve,
        plot_clusters_2d,
        plot_elbow,
        export_to_csv,
    )
except ImportError as err:
    sys.exit(
        f"Missing library: {err.name}\n"
        "Install the project and its dependencies from the project root:\n"
        "    python -m pip install -e ."
    )

# Degenerate data (e.g. identical points) is explained in plain English
# instead, so scikit-learn's technical warning is hidden.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

LINE = "=" * 60
RANDOM_STATE = 42       # fixed seed so the same choices give the same data
CENTRE_RADIUS = 5.0     # distance of each simulated group centre from (0, 0)
DEFAULT_CSV = "data/demo_data.csv"
OUTPUT_DIR = os.path.join("demo_output", "interactive_demo")
MAX_K = 10

GUIDE = """
WHAT IS CLUSTERING?

Clustering means sorting data points into groups (clusters) so that
points in the same group are similar and points in different groups
are different. Nobody tells the computer what the groups are: it has
to find them from the data alone.

Example: plot people by height and weight. You might see a group of
children and a group of adults. Clustering finds those groups for you.

HOW K-MEANS WORKS

K-means is the most common clustering method. You choose k, the
number of clusters, and it repeats two steps:
  1. Assign each point to its nearest centre (centroid).
  2. Move each centroid to the average of its points.
It stops when the centroids no longer move.

HOW DO WE KNOW IF IT WORKED?

  - Inertia: how far points are from their centroid, in total.
    Smaller means tighter clusters, but it always falls as k grows.
  - Silhouette score (-1 to 1): how well each point fits its own
    cluster compared with the next nearest one. Above 0.5 is good.

TRY IT

Make a dataset (option 2), look at it (option 3), then cluster it
(option 4). Try the wrong k on purpose and see what happens!
"""


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------

def ask_number(prompt, low, high, default, cast=int):
    """
    Ask for a number in [low, high], re-asking until the input is valid.

    Pressing Enter accepts the default. `cast` is int or float.
    """
    while True:
        answer = input(f"{prompt} [{low}-{high}, default {default}]: ").strip()
        if answer == "":
            return default
        try:
            value = cast(answer)
        except ValueError:
            kind = "a whole number" if cast is int else "a number"
            print(f"  Please enter {kind}.")
            continue
        if low <= value <= high:
            return value
        print(f"  Please enter a value between {low} and {high}.")


def ask_yes_no(prompt, default=True):
    """Ask a yes/no question and return True or False."""
    options = "Y/n" if default else "y/N"
    while True:
        answer = input(f"{prompt} [{options}]: ").strip().lower()
        if answer == "":
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  Please answer y or n.")


def pause():
    """Wait for Enter so the user can read the output before the menu."""
    input("\nPress Enter to return to the menu...")


def has_data(state):
    """Return True if a dataset is loaded; otherwise say what to do."""
    if state["data"] is None:
        print("\nThere is no dataset yet. Please choose option 2 first.")
        pause()
        return False
    return True


# ---------------------------------------------------------------------------
# Computation helpers (no printing)
# ---------------------------------------------------------------------------

def feature_matrix(data, standardise):
    """Return the x, y columns as a float array, optionally standardised."""
    X = select_features(data, ["x", "y"]).to_numpy(dtype=float)
    return standardise_features(X) if standardise else X


def match_rate(labels, true_labels):
    """
    Fraction of points that share a cluster with the majority of their own
    true group (1.0 means every cluster contains a single true group).

    Kept here, rather than using cluster_agreement from evaluation.py, so
    that this demo relies only on the package's original functions.
    """
    matched = sum(np.bincount(true_labels[labels == k]).max()
                  for k in np.unique(labels))
    return matched / len(labels)


def align_to_true(labels, true_labels):
    """
    Renumber clusters so each takes the number of the true group it mostly
    contains, where possible. Used only to colour the comparison plot.
    """
    mapping, used = {}, set()
    next_free = true_labels.max() + 1
    # Largest clusters choose first, so they keep their true group's colour
    by_size = sorted(np.unique(labels), key=lambda c: -np.sum(labels == c))
    for cluster in by_size:
        majority = np.bincount(true_labels[labels == cluster]).argmax()
        if majority in used:
            mapping[cluster] = next_free
            next_free += 1
        else:
            mapping[cluster] = majority
            used.add(majority)
    return np.array([mapping[label] for label in labels])


def silhouette_or_none(X, labels):
    """Return the silhouette score, or None if fewer than 2 clusters formed."""
    try:
        return silhouette_score_sklearn(X, labels)
    except ValueError:
        return None


def describe_silhouette(score):
    """Return a plain-English verdict for a silhouette score (or None)."""
    if score is None:
        return "not defined: fewer than two clusters were formed"
    if score > 0.7:
        return "excellent: the clusters are clearly separated"
    if score > 0.5:
        return "good: the clusters are reasonably well separated"
    if score > 0.25:
        return "weak: the clusters overlap quite a lot"
    return "poor: the data may not have real groups for this k"


def plot_comparison(X, true_labels, labels, centroids, k, axis_suffix):
    """
    Plot the true groups and the K-means clusters side by side, using the
    same axes and matching colours.
    """
    colours = {"cmap": "tab10", "vmin": 0, "vmax": 9, "s": 15}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5),
                                      sharex=True, sharey=True)
    left.scatter(X[:, 0], X[:, 1], c=true_labels, **colours)
    left.set_title("True groups (how the data was made)")
    right.scatter(X[:, 0], X[:, 1], c=align_to_true(labels, true_labels),
                  **colours)
    right.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="x",
                  s=100, label="Centroids")
    right.set_title(f"What K-means found (k = {k})")
    right.legend()
    for ax in (left, right):
        ax.set_xlabel("x" + axis_suffix)
        ax.grid(True)
    left.set_ylabel("y" + axis_suffix)
    fig.tight_layout()
    return fig


def save_and_show(fig, filename):
    """
    Save a figure to OUTPUT_DIR and display it without pausing the menu.
    Older plot windows are closed so only the newest one stays open.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to {path}")
    for number in plt.get_fignums():
        if number != fig.number:
            plt.close(number)
    if plt.get_backend().lower() != "agg":
        plt.show(block=False)
        plt.pause(0.5)


# ---------------------------------------------------------------------------
# Option 1: guide
# ---------------------------------------------------------------------------

def show_guide(state):
    """Print a short introduction to clustering."""
    print(GUIDE)
    pause()


# ---------------------------------------------------------------------------
# Option 2: make or load a dataset
# ---------------------------------------------------------------------------

def simulate_dataset():
    """
    Ask for the dataset settings and simulate 2D data around evenly spaced
    centres.

    Returns
    -------
    data : pandas.DataFrame
        Columns "x", "y" and "true_cluster".
    description : str
        Short summary of the settings, shown in the menu status.
    """
    print("\nYou will create groups of points around centres placed evenly")
    print("on a circle. The 'spread' controls how scattered each group is:")
    print("  small spread (e.g. 0.5) -> tight groups, easy to separate")
    print("  large spread (e.g. 3.0) -> groups overlap, hard to separate\n")

    n_groups = ask_number("Number of groups", 2, 6, 3)
    spread = ask_number("Spread of each group", 0.1, 5.0, 1.0, cast=float)
    n_points = ask_number("Total number of points", 30, 2000, 300)

    angles = np.linspace(0, 2 * np.pi, n_groups, endpoint=False)
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": list(CENTRE_RADIUS * np.cos(angles))},
        {"name": "y", "reps": list(CENTRE_RADIUS * np.sin(angles))},
    ])
    data = simulate_data(seed_df, n_points=n_points, cluster_std=spread,
                         random_state=RANDOM_STATE)
    description = f"simulated, {n_groups} groups, spread {spread}"
    return data, description


def choose_two_columns(df):
    """
    Ask the user to pick two numeric columns of df.

    Returns the list of the two chosen column names, or None if the file
    has fewer than two numeric columns.
    """
    numeric = [col for col in df.columns
               if pd.api.types.is_numeric_dtype(df[col])]
    if len(numeric) < 2:
        print("  This file needs at least two numeric columns.")
        return None

    print("\nNumeric columns in this file:")
    for i, col in enumerate(numeric, start=1):
        print(f"  {i}. {col}")
    first = ask_number("Column for the horizontal axis", 1, len(numeric), 1)
    while True:
        second = ask_number("Column for the vertical axis", 1, len(numeric),
                            2 if first != 2 else 1)
        if second != first:
            break
        print("  Please choose a different column from the first one.")
    return [numeric[first - 1], numeric[second - 1]]


def load_dataset():
    """
    Ask for a CSV path, load it and let the user pick two columns.

    Rows with missing values in the chosen columns are dropped.
    Returns (data, description), or (None, None) if loading failed.
    """
    path = input(f"\nPath to CSV file [default {DEFAULT_CSV}]: ").strip()
    path = path or DEFAULT_CSV
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"  File not found: {path}")
        return None, None
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        print(f"  Could not read {path} as a CSV file.")
        return None, None

    columns = choose_two_columns(df)
    if columns is None:
        return None, None
    data = select_features(df, columns).dropna()
    if len(data) < len(df):
        print(f"  Dropped {len(df) - len(data)} rows with missing values.")
    if len(data) < 3:
        print("  Not enough complete rows to cluster.")
        return None, None
    data = data.rename(columns={columns[0]: "x", columns[1]: "y"})
    description = f"{path}, columns {columns[0]} and {columns[1]}"
    return data.reset_index(drop=True), description


def make_dataset(state):
    """Menu action: simulate a new dataset or load one from a CSV file."""
    print("\n  1. Simulate a new dataset (recommended for beginners)")
    print("  2. Load a CSV file")
    print("  0. Back to the main menu")
    choice = ask_number("How do you want to get your data?", 0, 2, 1)
    if choice == 0:
        return
    if choice == 1:
        data, description = simulate_dataset()
    else:
        data, description = load_dataset()

    if data is None:
        print("No dataset loaded.")
    else:
        state.update(data=data, description=description, result=None)
        print(f"\nDataset ready: {len(data)} points ({description}).")
        print("Next step: look at it with option 3.")
    pause()


# ---------------------------------------------------------------------------
# Option 3: look at the data
# ---------------------------------------------------------------------------

def look_at_data(state):
    """Menu action: print summary statistics and plot the raw data."""
    if not has_data(state):
        return
    features = state["data"][["x", "y"]]

    print("\nSUMMARY STATISTICS")
    print("(mean = average, std = how spread out, min/max = range)\n")
    print(calculate_descriptive_statistics(features).round(2))

    corr = calculate_correlation(features).loc["x", "y"]
    print(f"\nCorrelation between x and y: {corr:.2f}")
    print("(close to +1 or -1: points lie near a straight line; "
          "close to 0: no linear trend)")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(features["x"], features["y"], color="grey", s=15)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Raw data (before clustering)")
    ax.grid(True)
    save_and_show(fig, "raw_data.png")

    print("\nLook at the plot: how many groups can you see?")
    print("Use that number as k when you cluster the data (option 4).")
    pause()


# ---------------------------------------------------------------------------
# Option 4: cluster the data
# ---------------------------------------------------------------------------

def cluster_data(state):
    """Menu action: run K-means with the user's settings and explain it."""
    if not has_data(state):
        return
    data = state["data"]

    print("\nCHOOSE YOUR SETTINGS\n")
    k = ask_number("How many clusters (k) should K-means look for?",
                   1, min(MAX_K, len(data)), 3)

    print("\nWhich K-means implementation?")
    print("  1. cluster_maker's own K-means (simple, one random start)")
    print("  2. scikit-learn's K-means (tries 10 starts, keeps the best)")
    use_sklearn = ask_number("Which K-means should be used?", 1, 2, 1) == 2

    print("\nStandardising rescales x and y to the same scale. It matters")
    print("when the columns are measured in very different units.")
    standardise = ask_yes_no("Standardise the data?", default=False)

    X = feature_matrix(data, standardise)
    algorithm = sklearn_kmeans if use_sklearn else kmeans
    labels, centroids = algorithm(X, k=k, random_state=RANDOM_STATE)
    inertia = compute_inertia(X, labels, centroids)

    print(f"\nRESULTS (k = {k})\n")
    for cluster in range(k):
        print(f"  Cluster {cluster}: {np.sum(labels == cluster)} points")
    print(f"\n  Inertia: {inertia:.1f}  (smaller = tighter clusters)")
    score = silhouette_or_none(X, labels)
    value = "-" if score is None else f"{score:.2f}"
    print(f"  Silhouette score: {value}  -> {describe_silhouette(score)}")

    true_labels = None
    if "true_cluster" in data:
        true_labels = data["true_cluster"].to_numpy()
        n_true = len(np.unique(true_labels))
        rate = match_rate(labels, true_labels)
        print(f"\n  The data was made with {n_true} groups; "
              f"you asked for {k}.")
        print(f"  {rate:.0%} of points are in a cluster made up mostly of "
              "their own true group.")
        if k < n_true:
            print("  With too few clusters, some true groups are merged.")
        elif k > n_true:
            print("  With too many clusters, some true groups are split up.")

    suffix = " (standardised)" if standardise else ""
    if true_labels is not None:
        fig = plot_comparison(X, true_labels, labels, centroids, k, suffix)
        print("\nThe plot shows the true groups next to what K-means found.")
        print("Where the colours differ, K-means made a different choice.")
    else:
        fig, ax = plot_clusters_2d(X, labels, centroids=centroids,
                                   title=f"K-means with k = {k}")
        fig.axes[-1].remove()  # drop the continuous colour bar: confusing here
        ax.set_xlabel("x" + suffix)
        ax.set_ylabel("y" + suffix)
    save_and_show(fig, f"clusters_k{k}.png")

    state["result"] = {"labels": labels, "k": k, "standardise": standardise}
    print("\nTry again with a different k, or make data with a bigger")
    print("spread, and see how the results change.")
    pause()


# ---------------------------------------------------------------------------
# Option 5: choose k
# ---------------------------------------------------------------------------

def find_best_k(state):
    """Menu action: compare k = 1..8 with the elbow curve and silhouette."""
    if not has_data(state):
        return
    # Default to the choice made in option 4, for consistent results
    last = state["result"]["standardise"] if state["result"] else False
    standardise = ask_yes_no("\nStandardise the data?", default=last)
    X = feature_matrix(state["data"], standardise)
    k_values = list(range(1, min(8, len(X) - 1) + 1))

    print("\nRunning K-means for each k from 1 to "
          f"{k_values[-1]}, please wait...")
    inertias = elbow_curve(X, k_values, random_state=RANDOM_STATE)
    scores = {}
    for k in k_values[1:]:
        labels, _ = sklearn_kmeans(X, k=k, random_state=RANDOM_STATE)
        score = silhouette_or_none(X, labels)
        if score is not None:
            scores[k] = score

    print("\n   k   inertia   silhouette")
    for k in k_values:
        if k in scores:
            bar = "#" * int(20 * max(scores[k], 0))
            sil = f"{scores[k]:.2f}  {bar}"
        else:
            sil = "  -"
        print(f"  {k:2d}  {inertias[k]:8.1f}   {sil}")

    print("\nHOW TO READ THIS")
    print("  Elbow method: inertia always falls as k grows, but it stops")
    print("  falling sharply at the right k: look for the 'elbow' in the")
    print("  plot.")
    print("  Silhouette: the highest score suggests the best k.")
    if scores:
        best_k = max(scores, key=scores.get)
        print(f"\n  Highest silhouette score: k = {best_k} "
              f"({scores[best_k]:.2f})")
    else:
        print("\n  No silhouette scores: the data did not split into groups.")

    fig, _ = plot_elbow(k_values, [inertias[k] for k in k_values],
                        title="Elbow curve: look for the bend")
    save_and_show(fig, "elbow_curve.png")
    pause()


# ---------------------------------------------------------------------------
# Option 6: save results
# ---------------------------------------------------------------------------

def save_results(state):
    """Menu action: save the data with its cluster labels to a CSV file."""
    if not has_data(state):
        return
    if state["result"] is None:
        print("\nThere are no clustering results yet. Run option 4 first.")
        pause()
        return

    default_path = os.path.join(OUTPUT_DIR, "clustered_data.csv")
    path = input(f"\nSave to [default {default_path}]: ").strip()
    path = path or default_path

    output = state["data"].copy()
    output["cluster"] = state["result"]["labels"]
    try:
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        export_to_csv(output, path)
    except OSError as err:
        print(f"  Could not save the file: {err}")
    else:
        print(f"  Saved {len(output)} rows with cluster labels to {path}")
    pause()


# ---------------------------------------------------------------------------
# Main menu
# ---------------------------------------------------------------------------

MENU = [
    ("1", "What is clustering?", show_guide),
    ("2", "Make or load a dataset", make_dataset),
    ("3", "Look at the data", look_at_data),
    ("4", "Cluster it", cluster_data),
    ("5", "How many clusters is best?", find_best_k),
    ("6", "Save results to CSV", save_results),
]


def show_menu(state):
    """Print the main menu and a one-line status of the current session."""
    print(f"\n{LINE}\n  CLUSTERING PLAYGROUND\n{LINE}")
    if state["data"] is None:
        print("  Status: no dataset yet. Start with option 2.")
    else:
        print(f"  Status: {len(state['data'])} points "
              f"({state['description']})")
        if state["result"] is not None:
            print(f"          last clustering used k = {state['result']['k']}")
    print()
    for key, label, _ in MENU:
        print(f"  {key}. {label}")
    print("  0. Quit")


def main():
    """Run the menu loop until the user quits."""
    state = {"data": None, "description": None, "result": None}
    actions = {key: action for key, _, action in MENU}

    print("\nWelcome! This program lets you explore clustering step by step.")
    print("If you are new to clustering, choose option 1 first.")

    while True:
        show_menu(state)
        choice = input("\nChoose an option: ").strip()
        if choice == "0":
            print("Goodbye!")
            break
        if choice in actions:
            actions[choice](state)
        else:
            print("  Please choose one of the numbers shown.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
