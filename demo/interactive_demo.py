###
## cluster_maker: interactive demonstration
## MA52109 Practical - University of Bath
###

"""
Interactive demonstration of the cluster_maker package.

Written for people who have never met clustering. The user creates some 2D
data, asks the computer to find groups (clusters) in it, and sees how each
choice changes the result.

Package modules used:
    dataframe_builder   - create the data
    algorithms          - K-means clustering
    evaluation          - inertia and silhouette score
    plotting_clustered  - cluster plot and elbow plot

Run it from the project root with:
    python demo/interactive_demo.py
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List

import numpy as np
import matplotlib.pyplot as plt

try:
    from cluster_maker import (
        compute_inertia,
        define_dataframe_structure,
        plot_clusters_2d,
        plot_elbow,
        silhouette_score_sklearn,
        simulate_data,
        sklearn_kmeans,
    )
except ImportError:
    print("Error: the package cluster_maker is not installed.")
    print("From the project root folder, run: python -m pip install -e .")
    sys.exit(1)

RANDOM_STATE = 42

# Centres (x, y) of the groups that can be created. The first n are used when
# the user asks for n groups, so the groups are always well apart.
CENTRES = [(-6.0, -6.0), (6.0, 6.0), (-6.0, 6.0), (6.0, -6.0), (0.0, 0.0)]
MIN_GROUPS, MAX_GROUPS = 2, len(CENTRES)
MIN_POINTS, MAX_POINTS = 30, 600
MIN_SPREAD, MAX_SPREAD = 0.5, 3.0
MIN_K, MAX_K = 2, 10
K_SCAN = list(range(2, 9))      # values of k tried by "Help me choose k"


def print_title(text: str) -> None:
    """Print a title between two lines, to separate the steps of the demo."""
    print("\n" + "=" * 62)
    print(text)
    print("=" * 62)


def ask_number(prompt: str, low: float, high: float, default: float,
               integer: bool = True) -> float:
    """
    Ask for a number between low and high, until the answer is valid.

    Parameters
    ----------
    prompt : str
        The question shown to the user.
    low, high : float
        Smallest and largest accepted values.
    default : float
        Value used when the user just presses Enter.
    integer : bool, default True
        If True only whole numbers are accepted.

    Returns
    -------
    value : int or float
    """
    while True:
        text = input(f"{prompt} ({low} to {high}, Enter = {default}): ").strip()
        if text == "":
            return default
        try:
            value = int(text) if integer else float(text)
        except ValueError:
            print(f"  Please type a {'whole ' if integer else ''}number, "
                  f"for example {default}.")
            continue
        if not low <= value <= high:
            print(f"  The value must be between {low} and {high}.")
            continue
        return value


def show_plots() -> None:
    """Open the plot window(s) and wait until the user closes them."""
    print("  (A plot window has opened. Close it to continue.)")
    plt.show()


def create_data(session: Dict[str, Any]) -> None:
    """
    Step 1: let the user design 2D data and show it.

    The choices (number of groups, number of points, spread) are used with
    define_dataframe_structure() and simulate_data() from cluster_maker.
    The data are stored in the session dictionary.
    """
    print_title("STEP 1 - Create some data")
    print("The computer makes points around a few centres (the 'true' groups).")
    n_groups = ask_number("How many groups?", MIN_GROUPS, MAX_GROUPS, 3)
    n_points = ask_number("How many points in total?", MIN_POINTS, MAX_POINTS, 150)
    print("Spread = how far points are from their centre:")
    print("0.5 is tightly packed, 3.0 is very spread out (the groups overlap).")
    spread = ask_number("How spread out is each group?", MIN_SPREAD, MAX_SPREAD,
                        1.0, integer=False)

    centres = CENTRES[:n_groups]
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [c[0] for c in centres]},
        {"name": "y", "reps": [c[1] for c in centres]},
    ])
    data = simulate_data(seed_df, n_points=n_points, cluster_std=spread,
                         random_state=RANDOM_STATE)

    session["X"] = data[["x", "y"]].to_numpy(dtype=float)
    session["n_groups"] = n_groups
    session["spread"] = spread
    print(f"\nCreated {n_points} points around {n_groups} centres, spread {spread}.")
    print("(The same choices always give the same points: the random seed is fixed.)")

    plt.figure(figsize=(7, 6))
    plt.scatter(session["X"][:, 0], session["X"][:, 1], s=15)
    plt.title("Your data: how many groups can you see?")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    show_plots()


def interpret_silhouette(score: float) -> str:
    """Return a plain-English reading of a silhouette score."""
    if score > 0.7:
        return "very clear groups"
    if score > 0.5:
        return "reasonable groups"
    if score > 0.25:
        return "weak groups"
    return "no real group structure"


def cluster_data(session: Dict[str, Any]) -> None:
    """
    Step 2: cluster the data with the number of groups chosen by the user.

    Prints the size of each group, the inertia and the silhouette score, says
    whether k matches the number of groups used to make the data, and plots
    the result.
    """
    print_title("STEP 2 - Find groups with K-means")
    if session["X"] is None:
        print("There is no data yet. Please use option 1 first.")
        return

    print("K-means places k centroids (group centres) in the data and gives each")
    print("point to its nearest centroid, again and again, until nothing changes.")
    k = ask_number("How many groups should the computer look for?", MIN_K, MAX_K, 3)
    X = session["X"]
    labels, centroids = sklearn_kmeans(X, k, random_state=RANDOM_STATE)

    print(f"\nResults for k = {k}:")
    for group in range(k):
        size = int(np.sum(labels == group))
        print(f"  Group {group + 1}: {size} {'point' if size == 1 else 'points'}")
    print(f"  Inertia = {compute_inertia(X, labels, centroids):.2f} "
          "(smaller = points closer to their centroid; always falls as k grows)")
    score = silhouette_score_sklearn(X, labels)
    print(f"  Silhouette = {score:.2f}: {interpret_silhouette(score)} "
          "(1 = best, 0 = overlapping groups)")

    n_groups = session["n_groups"]
    if k < n_groups:
        print(f"\nThe data were made with {n_groups} groups, you asked for {k}: "
              "some real groups were merged.")
    elif k > n_groups:
        print(f"\nThe data were made with {n_groups} groups, you asked for {k}: "
              "some real groups were split.")
    else:
        print(f"\nThe data were made with {n_groups} groups: k matches.")

    plot_clusters_2d(X, labels, centroids=centroids, title=f"K-means with k = {k}")
    show_plots()


def help_choose_k(session: Dict[str, Any]) -> None:
    """
    Step 3: try k = 2, ..., 8 and show which k describes the data best.

    Two clues are given: the inertia (elbow plot) and the silhouette score.
    """
    print_title("STEP 3 - Help me choose the number of groups")
    if session["X"] is None:
        print("There is no data yet. Please use option 1 first.")
        return

    X = session["X"]
    inertias: List[float] = []
    silhouettes: List[float] = []
    print("   k   inertia   silhouette")
    for k in K_SCAN:
        labels, centroids = sklearn_kmeans(X, k, random_state=RANDOM_STATE)
        inertias.append(compute_inertia(X, labels, centroids))
        silhouettes.append(silhouette_score_sklearn(X, labels))
        print(f"  {k:2d}  {inertias[-1]:8.1f}   {silhouettes[-1]:8.3f}")

    best = 0
    for i in range(len(K_SCAN)):
        if silhouettes[i] > silhouettes[best]:
            best = i
    print(f"\nClue 1: the silhouette is highest at k = {K_SCAN[best]}.")
    print("Clue 2: in the elbow plot, look for the k after which the curve")
    print("stops dropping steeply: more groups then gain little.")

    plot_elbow(K_SCAN, inertias, title="Elbow plot: inertia for each k")
    plt.figure(figsize=(7, 5))
    plt.bar(K_SCAN, silhouettes)
    plt.title("Silhouette score for each k (higher is better)")
    plt.xlabel("Number of groups (k)")
    plt.ylabel("Silhouette score")
    plt.grid(True)
    show_plots()


def show_menu(session: Dict[str, Any]) -> str:
    """Show the main menu and return the choice of the user ("1" to "4")."""
    print_title("MAIN MENU")
    if session["X"] is None:
        print("Data: none yet")
    else:
        print(f"Data: {len(session['X'])} points, {session['n_groups']} true "
              f"groups, spread {session['spread']}")
    print("  1. Create data")
    print("  2. Find groups (cluster the data)")
    print("  3. Help me choose the number of groups")
    print("  4. Quit")
    while True:
        text = input("Your choice: ").strip()
        if text in ("1", "2", "3", "4"):
            return text
        print("  Please type 1, 2, 3 or 4.")


def main() -> None:
    """Run the interactive demonstration."""
    print_title("Welcome to the cluster_maker demonstration")
    print("Clustering means finding groups of similar points in data, without")
    print("being told in advance which point belongs where.")
    print("Create data, look for groups, and see how your choices change the")
    print("answer. Press Enter to accept a suggested value, Ctrl+C to leave.")

    session: Dict[str, Any] = {"X": None, "n_groups": None, "spread": None}
    steps = {"1": create_data, "2": cluster_data, "3": help_choose_k}
    try:
        while True:
            choice = show_menu(session)
            if choice == "4":
                break
            steps[choice](session)
    except (KeyboardInterrupt, EOFError):
        print()
    print("\nThank you for trying cluster_maker. Goodbye!")


if __name__ == "__main__":
    main()
