"""
Interactive introduction to clustering with cluster_maker (Task 3).

A menu-based demo for first-year students who haven't come across clustering
before. You can make your own dataset or load the example one, look at it,
decide how to cluster it, and then see what your choices did through plots
and simple explanations of the results.

Modules of cluster_maker used: dataframe_builder, data_analyser,
preprocessing, algorithms, evaluation, plotting_clustered and data_exporter.

Usage (from the project root):
    python demo/interactive_demo.py
"""

from __future__ import annotations

import os
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker import (
    calculate_descriptive_statistics,
    compute_inertia,
    define_dataframe_structure,
    elbow_curve,
    export_to_csv,
    kmeans,
    plot_clusters_2d,
    plot_elbow,
    select_features,
    silhouette_score_sklearn,
    simulate_data,
    sklearn_kmeans,
    standardise_features,
)

EXAMPLE_FILE = os.path.join("data", "demo_data.csv")
OUTPUT_DIR = os.path.join("demo_output", "interactive_demo")
SPREADS = {1: ("tight", 0.5), 2: ("medium", 1.0), 3: ("loose", 2.0)}
RANDOM_STATE = 42


class QuitDemo(Exception):
    """Used to leave the demo when the user types q at any prompt."""


# ---------------------------------------------------------------------------
# Input helpers: every prompt is validated, so wrong input never crashes
# ---------------------------------------------------------------------------

def ask(prompt: str) -> str:
    """Read what the user types, and quit the demo if they type q."""
    try:
        answer = input(prompt).strip()
    except EOFError:
        raise QuitDemo
    if answer.lower() == "q":
        raise QuitDemo
    return answer


def ask_int(prompt: str, low: int, high: int, default: int) -> int:
    """Ask the user for a whole number in the allowed range. Pressing Enter uses the default."""
    while True:
        answer = ask(f"{prompt} [{low}-{high}, Enter = {default}]: ")
        if answer == "":
            return default
        if answer.isdigit() and low <= int(answer) <= high:
            return int(answer)
        print(f"  Please type a whole number from {low} to {high}.")


def ask_yes_no(prompt: str, default: bool) -> bool:
    """Ask a yes or no question. Pressing Enter uses the default answer."""
    hint = "Y/n" if default else "y/N"
    while True:
        answer = ask(f"{prompt} [{hint}]: ").lower()
        if answer == "":
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  Please type y or n.")


def pause() -> None:
    """Wait for the user to press Enter, so they have time to read the output before the menu comes back."""
    ask("\nPress Enter to go back to the menu (or q to quit)... ")


def show_figure(fig: plt.Figure, filename: str) -> None:
    """Save the plot to the output folder and show it on screen until the user closes the window."""
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150)
    print(f"  Plot saved to {path}")
    print("  A plot window has opened - close it to continue.")
    plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# The demo
# ---------------------------------------------------------------------------

class ClusteringDemo:
    """Keeps track of the current dataset and the latest clustering result as the user moves around the menu."""

    def __init__(self) -> None:
        """Start with no data loaded and nothing clustered yet."""
        self.data: Optional[pd.DataFrame] = None
        self.features: List[str] = []
        self.description = "no data yet"
        self.true_groups: Optional[int] = None
        self.last_labels: Optional[np.ndarray] = None

    # --- 1. Data -------------------------------------------------------------

    def choose_data(self) -> None:
        """Let the user either make their own dataset or load the example file."""
        print("\nWhere should the data come from?")
        print("  1. Make my own data (you choose how many groups and how spread out)")
        print("  2. Load the example file data/demo_data.csv")
        if ask_int("Your choice", 1, 2, 1) == 2:
            self.load_example()
        else:
            self.simulate()

    def simulate(self) -> None:
        """Make a 2D dataset with dataframe_builder, using the number of groups and spread the user picked."""
        n_groups = ask_int("How many groups should the data have?", 2, 6, 3)
        print("How spread out should each group be?")
        for key, (name, std) in SPREADS.items():
            print(f"  {key}. {name} (standard deviation {std})")
        spread_name, std = SPREADS[ask_int("Your choice", 1, 3, 1)]

        # Place the group centres evenly around a circle so they are well apart
        angles = np.linspace(0, 2 * np.pi, n_groups, endpoint=False)
        seed_df = define_dataframe_structure([
            {"name": "x", "reps": list(6 * np.cos(angles))},
            {"name": "y", "reps": list(6 * np.sin(angles))},
        ])
        self.data = simulate_data(seed_df, n_points=100 * n_groups,
                                  cluster_std=std, random_state=RANDOM_STATE)
        self.features = ["x", "y"]
        self.true_groups = n_groups
        self.last_labels = None
        self.description = f"simulated: {n_groups} groups, {spread_name} spread"
        print(f"\nCreated {len(self.data)} points in {n_groups} groups ({spread_name} spread).")
        print("You know the right answer here, so you can check whether clustering finds it!")

    def load_example(self) -> None:
        """Load the example CSV file and use its first two numeric columns so it can be plotted in 2D."""
        if not os.path.exists(EXAMPLE_FILE):
            print(f"  Sorry, {EXAMPLE_FILE} was not found. Run the demo from the project root.")
            return
        df = pd.read_csv(EXAMPLE_FILE)
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        self.data = df
        self.features = numeric[:2]
        self.true_groups = None
        self.last_labels = None
        self.description = f"example file, features {self.features[0]} and {self.features[1]}"
        print(f"\nLoaded {len(df)} points. Using the features {self.features[0]} and "
              f"{self.features[1]} so the data can be drawn in 2D.")

    def require_data(self) -> bool:
        """Check that some data has been loaded, and if not, tell the user to load some first."""
        if self.data is None:
            print("\n  There is no data yet - choose option 1 first.")
            return False
        return True

    def feature_matrix(self, standardise: bool) -> np.ndarray:
        """Get the chosen feature columns as a NumPy array, standardising them if asked to."""
        X = select_features(self.data, self.features).to_numpy(dtype=float)
        return standardise_features(X) if standardise else X

    # --- 2. Explore ------------------------------------------------------------

    def explore(self) -> None:
        """Print some summary statistics and show a plain scatter plot of the data before any clustering."""
        if not self.require_data():
            return
        print("\nSummary of the data (each column is one feature):")
        print(calculate_descriptive_statistics(self.data[self.features]).round(2).to_string())
        print("\nLook at the plot: how many groups can YOU see? Clustering tries to find them.")
        X = self.feature_matrix(standardise=False)
        fig, ax = plt.subplots()
        ax.scatter(X[:, 0], X[:, 1], s=10, color="grey")
        ax.set_xlabel(self.features[0])
        ax.set_ylabel(self.features[1])
        ax.set_title("Your data before clustering")
        show_figure(fig, "data.png")

    # --- 3. Cluster ------------------------------------------------------------

    def cluster(self) -> None:
        """Run K-means with the options the user picks, then explain the scores and show the clusters."""
        if not self.require_data():
            return
        print("\nK-means splits the data into k groups. Each group has a centre, and every")
        print("point joins the group whose centre is closest.")
        default_k = self.true_groups or 3
        k = ask_int("How many groups (k) should K-means look for?", 2, 10, default_k)
        print("Which version of K-means?")
        print("  1. sklearn_kmeans - tries 10 starting points and keeps the best (more reliable)")
        print("  2. kmeans - the package's own version, a single start (can get stuck)")
        algorithm = ask_int("Your choice", 1, 2, 1)
        standardise = ask_yes_no("Standardise the features first (put them on the same scale)?", True)

        X = self.feature_matrix(standardise)
        if algorithm == 1:
            labels, centroids = sklearn_kmeans(X, k=k, random_state=RANDOM_STATE)
            name = "sklearn_kmeans"
        else:
            labels, centroids = kmeans(X, k=k, random_state=RANDOM_STATE)
            name = "kmeans"
        self.last_labels = labels

        inertia = compute_inertia(X, labels, centroids)
        silhouette = silhouette_score_sklearn(X, labels)
        print(f"\nResult with k = {k} ({name}):")
        print(f"  Group sizes : {', '.join(str(n) for n in np.bincount(labels))} points")
        print(f"  Inertia     : {inertia:.1f}  (total squared distance of points to their centre;"
              " smaller = tighter groups)")
        print(f"  Silhouette  : {silhouette:.3f}  ({describe_silhouette(silhouette)})")
        if self.true_groups is not None:
            verdict = "matches" if k == self.true_groups else "does not match"
            print(f"  Your data really has {self.true_groups} groups, so k = {k} {verdict}.")
        print("Try a different k next time and compare the scores and the picture!")

        scale = "standardised " if standardise else ""
        fig, ax = plot_clusters_2d(X, labels, centroids=centroids,
                                   title=f"{name}, k = {k} (silhouette {silhouette:.2f})")
        ax.set_xlabel(f"{scale}{self.features[0]}")
        ax.set_ylabel(f"{scale}{self.features[1]}")
        show_figure(fig, f"clusters_k{k}.png")

    # --- 4. Choose k -----------------------------------------------------------

    def choose_k(self) -> None:
        """Try every k from 2 to 8 and use the elbow curve and silhouette scores to suggest the best one."""
        if not self.require_data():
            return
        print("\nHow do we choose k when we don't know the answer? Two common tools:")
        print("  - Elbow curve: inertia always falls as k grows; look for the 'bend' where it")
        print("    stops falling quickly.")
        print("  - Silhouette score: higher is better; pick the k with the highest score.")
        X = self.feature_matrix(standardise=True)
        k_values = list(range(2, 9))
        inertias = elbow_curve(X, k_values, random_state=RANDOM_STATE, use_sklearn=True)
        scores = [silhouette_score_sklearn(X, sklearn_kmeans(X, k, random_state=RANDOM_STATE)[0])
                  for k in k_values]
        best_k = k_values[int(np.argmax(scores))]

        print("\n  k   inertia   silhouette")
        for k in k_values:
            marker = "  <- best silhouette" if k == best_k else ""
            print(f"  {k:<3} {inertias[k]:8.1f}   {scores[k - 2]:.3f}{marker}")
        print(f"\nThe silhouette score suggests k = {best_k}.")
        if self.true_groups is not None:
            print(f"(The data was made with {self.true_groups} groups.)")

        fig, ax = plot_elbow(k_values, [inertias[k] for k in k_values],
                             title="Elbow curve: look for the bend")
        ax.axvline(best_k, color="tab:orange", linestyle="--", label=f"best silhouette, k = {best_k}")
        ax.legend()
        show_figure(fig, "elbow.png")

    # --- 5. Save ---------------------------------------------------------------

    def save(self) -> None:
        """Save the data, along with the latest cluster labels, to a CSV file."""
        if not self.require_data():
            return
        if self.last_labels is None:
            print("\n  Run a clustering first (option 3), then you can save it.")
            return
        out = self.data.copy()
        out["cluster"] = self.last_labels
        path = os.path.join(OUTPUT_DIR, "clustered_data.csv")
        export_to_csv(out, path)
        print(f"\nSaved {len(out)} rows with their cluster labels to {path}")


def describe_silhouette(score: float) -> str:
    """Turn a silhouette score into a short description a beginner can understand."""
    if score > 0.7:
        return "excellent: groups are clearly separated"
    if score > 0.5:
        return "good: groups are reasonably separated"
    if score > 0.25:
        return "weak: groups overlap a lot"
    return "poor: there is little real group structure"


def print_guide() -> None:
    """Print a short, simple explanation of what clustering is, for complete beginners."""
    print("""
What is clustering?
-------------------
Clustering means sorting data points into groups ("clusters") so that points in
the same group are similar and points in different groups are not - without
being told the right answer in advance. For example, a shop might group its
customers by how often and how much they spend.

This demo uses K-means:
  1. Choose k, the number of groups.
  2. Place k centres, then put every point in the group of its nearest centre.
  3. Move each centre to the middle of its group, and repeat until nothing changes.

Things to try:
  - Make data with 4 groups and cluster it with k = 2, 4 and 6. What goes wrong?
  - Compare a tight and a loose spread. Which is easier to cluster, and why?
  - Use option 4 to see how the elbow curve and silhouette score pick k.""")


def main() -> None:
    """Keep showing the main menu and running the chosen option until the user quits."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    demo = ClusteringDemo()
    actions = {
        1: ("Create or load a dataset", demo.choose_data),
        2: ("Look at the data", demo.explore),
        3: ("Cluster the data (choose k and the method)", demo.cluster),
        4: ("Help me choose k (elbow curve and silhouette)", demo.choose_k),
        5: ("Save the last clustering to a CSV file", demo.save),
        6: ("What is clustering? (short guide)", print_guide),
    }
    print("=" * 64)
    print("  Welcome to the cluster_maker interactive clustering demo")
    print("=" * 64)
    print("Type the number of an option and press Enter. Type q at any prompt to quit.")
    print("New to clustering? Start with option 6, then 1, 2 and 3.")

    try:
        while True:
            print(f"\n--- Main menu  (current data: {demo.description}) ---")
            for key, (label, _) in actions.items():
                print(f"  {key}. {label}")
            print("  0. Quit")
            choice = ask_int("Choose an option", 0, len(actions), 6 if demo.data is None else 3)
            if choice == 0:
                break
            actions[choice][1]()
            pause()
    except (QuitDemo, KeyboardInterrupt):
        pass
    print(f"\nThanks for trying the demo! Any plots you made are saved in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
