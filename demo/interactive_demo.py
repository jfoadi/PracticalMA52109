###
## cluster_maker: interactive demo for first-year students
## Evgenii Kondratenko - University of Bath
## 04/12/2026
###
"""
Interactive introduction to clustering with the cluster_maker package.

The student makes a small dataset, then explores four short lessons from a menu:
  A. watch k-means find groups one step at a time;
  B. guess the number of groups, check the guess and analyse the clusters found;
  C. the units trap: why features must be standardised before clustering;
  D. save a take-away report of the session.
Every choice prints an explanation and saves a figure to demo_output/interactive_demo/.

Run from the project root:
    python demo/interactive_demo.py                 menu (scripted tour if there is no keyboard)
    python demo/interactive_demo.py --tour          scripted tour of every lesson, no prompts
    python demo/interactive_demo.py --groups 5 --spread loose --seed 7
    printf "1\n5\nloose\n3\n4\n0\n" | python demo/interactive_demo.py    your own answers
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.preprocessing import standardise_features
from cluster_maker.algorithms import (init_centroids, assign_clusters, update_centroids,
                                      sklearn_kmeans)
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn, elbow_curve
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow
from cluster_maker.data_analyser import calculate_descriptive_statistics, calculate_correlation
from cluster_maker.data_exporter import export_to_csv, export_formatted

OUTPUT_DIR = os.path.join("demo_output", "interactive_demo")
SPREADS: Dict[str, float] = {"tight": 0.5, "medium": 1.2, "loose": 2.5}
FEATURES = ["x", "y"]
K_RANGE = list(range(2, 9))
# Tour: dataset (4 groups, medium) -> A (k = 4) -> B (guess 3) -> C (predict raw) -> D -> finish
TOUR_ANSWERS = ["1", "4", "medium", "2", "4", "3", "3", "4", "raw", "5", "0"]


class Session:
    """State of one run: dataset, answer source (tour iterator or keyboard), saved files, log."""

    def __init__(self, answers: Optional[Iterator[str]], seed: int) -> None:
        self.answers = answers
        self.seed = seed
        self.data: Optional[pd.DataFrame] = None
        self.last_clustered: Optional[pd.DataFrame] = None
        self.n_groups = 0
        self.figure_count = 0
        self.saved: List[Tuple[str, str]] = []
        self.log: List[Dict[str, str]] = []

    def set_data(self, n_groups: int, spread: str) -> None:
        """Make the current dataset: n_groups groups with the named spread."""
        self.n_groups = n_groups
        self.data = make_blobs(n_groups, SPREADS[spread], self.seed)

    def ask(self, question: str, default: str) -> str:
        """Return the next answer (scripted or typed); Enter gives the default."""
        prompt = f"{question} [{default}]: "
        if self.answers is not None:
            answer = next(self.answers, default) or default
            print(f"{prompt}{answer}   (tour)")
            return answer
        try:
            answer = input(prompt).strip() or default
            if not sys.stdin.isatty():
                print(answer)  # answers piped in are not echoed by input(), so show them
        except EOFError:
            if self.log or self.data is not None:
                raise
            # No keyboard input at all (e.g. stdin redirected on Windows): run the tour instead.
            print("\n  No keyboard input available, so the scripted tour runs instead.")
            self.answers = iter(TOUR_ANSWERS)
            return self.ask(question, default)
        return answer

    def ask_choice(self, question: str, default: str, choices: List[str]) -> str:
        """Ask for one of the given words (case ignored), repeating until it is valid."""
        while True:
            text = self.ask(question, default).lower()
            if text in choices:
                return text
            print(f"  '{text}' is not one of {', '.join(choices)}. Please try again.")

    def ask_int(self, question: str, default: int, low: int, high: int) -> int:
        """Ask for a whole number between low and high, repeating until it is valid."""
        while True:
            text = self.ask(f"{question} ({low}-{high})", str(default))
            if text.lstrip("-").isdigit() and low <= int(text) <= high:
                return int(text)
            print(f"  '{text}' is not a whole number between {low} and {high}. "
                  "Please try again.")

    def save(self, fig: plt.Figure, name: str, meaning: str) -> str:
        """Save a figure as NN_name.png in OUTPUT_DIR, close it and record what it shows."""
        self.figure_count += 1
        filename = f"{self.figure_count:02d}_{name}.png"
        path = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.saved.append((filename, meaning))
        print(f"  Figure saved: {path}\n    -> {meaning}")
        return path

    def record(self, lesson: str, choice: str, result: str) -> None:
        """Add one line to the session log used by the take-away report."""
        self.log.append({"lesson": lesson, "your choice": choice, "result": result})


# ---------------------------------------------------------------- computation
def make_blobs(n_groups: int, spread: float, seed: int, n_points: int = 300) -> pd.DataFrame:
    """Simulate n_groups round groups (std `spread`) centred evenly on a circle of radius 6.

    Returns a DataFrame with columns x, y and true_cluster.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, n_groups, endpoint=False)
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": list(np.round(6.0 * np.cos(angles), 3))},
        {"name": "y", "reps": list(np.round(6.0 * np.sin(angles), 3))},
    ])
    return simulate_data(seed_df, n_points=n_points, cluster_std=spread, random_state=seed)


def purity(found: np.ndarray, true: np.ndarray) -> float:
    """Share of points whose found cluster's most common true group is their own group."""
    matched = sum(np.bincount(true[found == c]).max() for c in np.unique(found))
    return matched / len(true)


def elbow_bend(k_values: List[int], inertias: List[float]) -> int:
    """Return the k where the inertia drop before k is largest relative to the drop after k."""
    ratios = [(inertias[i - 1] - inertias[i]) / max(inertias[i] - inertias[i + 1], 1e-12)
              for i in range(1, len(inertias) - 1)]
    return k_values[1 + int(np.argmax(ratios))]


def run_steps(X: np.ndarray, k: int, seed: int) -> list:
    """Run k-means step by step with the package's building blocks.

    Returns a list of (step, labels, centroids, distance the centres then moved).
    """
    centroids = init_centroids(X, k, random_state=seed)
    snapshots = []
    for step in range(1, 51):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, k, random_state=seed)
        moved = float(np.linalg.norm(new_centroids - centroids))
        snapshots.append((step, labels, centroids, moved))
        centroids = new_centroids
        if moved < 1e-4:
            break
    return snapshots


def check_k(X: np.ndarray, seed: int) -> Tuple[pd.DataFrame, int, int, Dict[int, float]]:
    """Score every k in K_RANGE with inertia and silhouette.

    Returns (table of k/inertia/silhouette, best silhouette k, elbow bend k, inertia per k).
    """
    inertias = elbow_curve(X, [1] + K_RANGE, random_state=seed)
    table = pd.DataFrame([{"k": k, "inertia": inertias[k], "silhouette": silhouette_score_sklearn(
        X, sklearn_kmeans(X, k, random_state=seed)[0])} for k in K_RANGE])
    best_k = int(table.loc[table["silhouette"].idxmax(), "k"])
    bend_k = elbow_bend([1] + K_RANGE, [inertias[k] for k in [1] + K_RANGE])
    return table, best_k, bend_k, inertias


def cluster_summary(clustered: pd.DataFrame, k: int) -> pd.DataFrame:
    """Size, mean, std and x-y correlation of each cluster, from cluster_maker.data_analyser."""
    summary = {}
    for c in range(k):
        rows = clustered.loc[clustered["cluster"] == c, FEATURES]
        stats = calculate_descriptive_statistics(rows)
        summary[f"cluster {c}"] = {
            "size": int(stats.loc["count", "x"]),
            "mean x": stats.loc["mean", "x"], "mean y": stats.loc["mean", "y"],
            "std x": stats.loc["std", "x"], "std y": stats.loc["std", "y"],
            "corr x-y": calculate_correlation(rows).loc["x", "y"]}
    summary_df = pd.DataFrame(summary).T.round(2)
    summary_df["size"] = summary_df["size"].astype(int)
    return summary_df


# --------------------------------------------------------------- presentation
CENTRE = Line2D([0], [0], marker="h", linestyle="", markersize=12, markerfacecolor="lightgrey",
                markeredgecolor="black", label="Centres")


def colour(cluster: int) -> tuple:
    """Colour of cluster number `cluster`: the same tab10 entry in every figure of the demo."""
    return plt.get_cmap("tab10")(cluster % 10)


def cluster_handles(n_clusters: int) -> List[Line2D]:
    """Legend handles "Cluster 0" ... "Cluster n-1" in the shared colours."""
    return [Line2D([0], [0], marker="o", linestyle="", color=colour(c), label=f"Cluster {c}")
            for c in range(n_clusters)]


def scatter_clusters(ax: plt.Axes, X: np.ndarray, labels: np.ndarray,
                     centres: Optional[np.ndarray] = None) -> None:
    """Scatter X on ax, one colour per cluster; given two centres, draw the cut between them."""
    for c in np.unique(labels):
        ax.scatter(X[labels == c, 0], X[labels == c, 1], s=12, alpha=0.8, color=colour(int(c)))
    if centres is not None:
        xlim, ylim = ax.get_xlim(), ax.get_ylim()  # the infinite cut must not rescale the axes
        mid, d = centres.mean(axis=0), centres[1] - centres[0]
        ax.axline(mid, mid + np.array([-d[1], d[0]]), color="black", linestyle="--",
                  linewidth=1.5)
        ax.set(xlim=xlim, ylim=ylim)


def plot_elbow_marked(k_values: List[int], inertias: List[float], bend_k: int,
                      title: str) -> plt.Figure:
    """Wrap plotting_clustered.plot_elbow: integer k ticks, a dashed orange line at the bend."""
    fig, ax = plot_elbow(k_values, inertias, title=title)
    ax.axvline(bend_k, color="tab:orange", linestyle="--", linewidth=2,
               label=f"bend at k = {bend_k}")
    ax.set(xticks=k_values, ylabel="Inertia (total squared distance to centres)")
    ax.legend()
    fig.set_size_inches(8, 6)
    fig.tight_layout()
    return fig


def plot_silhouette_bars(k_values: List[int], scores: List[float], best_k: int,
                         title: str) -> plt.Figure:
    """Silhouette score against k as bars from 0, the best k in orange, values above the bars."""
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(k_values, scores, width=0.7,
                  color=["tab:orange" if k == best_k else "tab:blue" for k in k_values])
    ax.bar_label(bars, labels=[f"{s:.3f}" for s in scores], padding=2, fontsize=8)
    ax.set(xticks=k_values, xlabel="Number of clusters (k)", ylabel="Silhouette score",
           title=title, ylim=(min(0.0, min(scores)), 1.12 * max(scores)))
    ax.legend(handles=[Patch(color="tab:orange", label=f"best k = {best_k}")])
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_clusters_legend(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray,
                         title: str) -> plt.Figure:
    """Wrap plotting_clustered.plot_clusters_2d: legend "Cluster i" instead of a colourbar."""
    fig, ax = plot_clusters_2d(X, labels, centroids=centroids, title=title)
    ax.collections[0].colorbar.remove()
    for artist in ax.collections:
        artist.set_clim(0, 9)  # cluster i gets tab10 colour i, as in every other figure
    ax.legend(handles=cluster_handles(len(centroids)) + [CENTRE], loc="upper left",
              bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    ax.set(xlabel="x", ylabel="y")
    ax.set_aspect("equal")
    fig.set_size_inches(8, 6)
    fig.tight_layout()
    return fig


def plot_dataset(data: pd.DataFrame) -> plt.Figure:
    """The unlabelled points in grey: what the computer sees before clustering."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(data["x"], data["y"], color="tab:gray", s=12, alpha=0.8)
    ax.set(xlabel="x", ylabel="y",
           title=f"What the computer sees: {len(data)} unlabelled points")
    ax.set_aspect("equal")
    return fig


def plot_steps(X: np.ndarray, snapshots: list, k: int) -> Tuple[plt.Figure, List[float]]:
    """First, second and last k-means step side by side, with the path of the centres so far."""
    shown = [snapshots[0], snapshots[min(1, len(snapshots) - 1)], snapshots[-1]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharex=True, sharey=True)
    inertia_shown = []
    for ax, (shown_step, labels, cents, _) in zip(axes, shown):
        inertia_shown.append(compute_inertia(X, labels, cents))
        scatter_clusters(ax, X, labels)
        trail = np.array([c for s, _, c, _ in snapshots if s <= shown_step])  # centres so far
        ax.plot(trail[:, :, 0], trail[:, :, 1], color="black", alpha=0.4, linewidth=1,
                marker=".", markersize=4)
        ax.scatter(cents[:, 0], cents[:, 1], color=[colour(c) for c in range(k)], marker="h",
                   s=200, edgecolor="black", linewidths=1.5, zorder=3)
        ax.set(title=f"Step {shown_step}: inertia {inertia_shown[-1]:.0f}",
               xlabel="x", ylabel="y")
        ax.set_aspect("equal")
    path = Line2D([0], [0], color="black", alpha=0.4, marker=".",
                  label="Path of the centres so far")
    fig.legend(handles=cluster_handles(k) + [CENTRE, path], loc="lower center", ncol=k + 2)
    fig.suptitle(f"k = {k}: the centres (hexagons) settle after {len(snapshots)} steps; "
                 f"inertia falls from {inertia_shown[0]:.0f} to {inertia_shown[-1]:.0f}")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return fig, inertia_shown


def plot_distributions(clustered: pd.DataFrame, k: int) -> plt.Figure:
    """Overlaid histograms of x and y per cluster, each cluster's mean and the overall mean."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, feature in zip(axes, FEATURES):
        edges = np.histogram_bin_edges(clustered[feature], bins=20)  # same bins for all
        for c in range(k):
            values = clustered.loc[clustered["cluster"] == c, feature]
            ax.hist(values, bins=edges, alpha=0.4, edgecolor="white", color=colour(c))
            ax.axvline(values.mean(), color=colour(c), linestyle="--", linewidth=2)
        ax.axvline(clustered[feature].mean(), color="black", linewidth=2)
        ax.set(xlabel=feature, ylabel="Number of points")
    extra = [Line2D([0], [0], color="grey", linestyle="--", linewidth=2, label="Cluster mean"),
             Line2D([0], [0], color="black", linewidth=2, label="Overall mean")]
    fig.legend(handles=cluster_handles(k) + extra, loc="lower center", ncol=k + 2)
    fig.suptitle(f"The {k} clusters sit around different means (dashed) in x and y; "
                 "the overall mean is black")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return fig


def plot_units(panels: list, p_raw: float, p_std: float) -> plt.Figure:
    """Raw against standardised k-means, each drawn in the space it worked in, with its cut."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (name, points, labels, centres, p, xlabel, ylabel) in zip(axes, panels):
        scatter_clusters(ax, points, labels, centres)
        ax.set(title=f"{name}: {p:.0%} in their own group", xlabel=xlabel, ylabel=ylabel)
    axes[1].set_aspect("equal")  # the raw panel mixes metres and millimetres: free scales
    cut = Line2D([0], [0], color="black", linestyle="--",
                 label="Cut made by k-means (halfway between the centres)")
    fig.legend(handles=cluster_handles(2) + [cut], loc="lower center", ncol=3)
    fig.suptitle(f"Raw k-means cuts horizontally along y, the millimetre noise "
                 f"({p_raw:.0%} right); standardised, it cuts along x ({p_std:.0%} right)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return fig


# -------------------------------------------------------------------- lessons
def ensure_data(session: Session) -> None:
    """Create the default dataset if the student starts a lesson before making one."""
    if session.data is None:
        print("  No dataset yet, so a default one is made first (4 groups, medium spread).")
        session.set_data(4, "medium")


def lesson_dataset(session: Session) -> None:
    """Menu 1: the student chooses how many groups to hide and how spread out they are."""
    print("\n=== 1. Make a dataset ===")
    print("You are going to hide some groups of points in a picture. Later the computer will try")
    print("to find them without being told where they are. "
          "Tight groups are easy, loose ones overlap.")
    n_groups = session.ask_int("How many groups should the data contain?", 4, 2, 6)
    spread = session.ask_choice("How spread out are the groups: tight, medium or loose?",
                                "medium", list(SPREADS))
    session.set_data(n_groups, spread)
    n = len(session.data)
    stats = calculate_descriptive_statistics(session.data[FEATURES])
    print(f"\n  Made {n} points in {n_groups} {spread} groups. Summary of the two features:")
    print(stats.loc[["mean", "std", "min", "max"]].round(2).to_string())
    session.save(plot_dataset(session.data), "dataset",
                 f"{n} points without labels; try to count the groups yourself")
    session.record("1 dataset", f"{n_groups} groups, {spread}", f"{n} points")


def lesson_steps(session: Session) -> None:
    """Menu 2 (lesson A): run k-means one step at a time with the package's building blocks."""
    ensure_data(session)
    print("\n=== A. Watch k-means think ===")
    print("k-means repeats two simple moves: (1) give every point to its nearest centre,")
    print("(2) move each centre to the middle of its points. "
          "It stops when the centres stop moving.")
    k = session.ask_int("How many centres (k) should it use?", session.n_groups, 1, 8)
    X = session.data[FEATURES].to_numpy()
    snapshots = run_steps(X, k, session.seed)
    print(f"\n  {'step':>4}  {'centres moved':>13}  {'inertia':>9}")
    for step, labels, centroids, moved in snapshots:
        print(f"  {step:>4}  {moved:>13.3f}  {compute_inertia(X, labels, centroids):>9.1f}")
    steps = len(snapshots)
    print(f"\n  Finished after {steps} steps. "
          "Inertia is the total squared distance from points to")
    print("  their centre: it can only go down, and it stops changing once the centres settle.")
    fig, inertia_shown = plot_steps(X, snapshots, k)
    session.save(fig, f"kmeans_steps_k{k}",
                 f"first, second and last of {steps} steps; the hexagon centres move, "
                 f"inertia {inertia_shown[0]:.0f} to {inertia_shown[-1]:.0f}")
    session.record("A steps", f"k = {k}", f"settled after {steps} steps")


def lesson_guess(session: Session) -> None:
    """Menu 3 (lesson B): guess the number of groups, check it two ways, analyse the clusters."""
    ensure_data(session)
    print("\n=== B. Guess, check, then analyse ===")
    print("Look at the dataset figure. How many groups do you see? "
          "The computer will check your")
    print("guess with two measures, then you will look inside the groups it found.")
    guess = session.ask_int("Your guess for the number of groups", 3, 2, 8)
    X = session.data[FEATURES].to_numpy()
    table, best_k, bend_k, inertias = check_k(X, session.seed)
    best_sil = table["silhouette"].max()
    print("\n  Silhouette (near 1 = points sit well inside their group, near 0 = groups overlap)")
    print("  and inertia (total distance to centres; always falls as k grows, look for the bend):")
    print(table.round({"inertia": 1, "silhouette": 3}).to_string(index=False))
    print(f"\n  You said {guess}. Silhouette is highest at k = {best_k} ({best_sil:.3f}); "
          f"the elbow bends at k = {bend_k}. You made {session.n_groups} groups.")
    if guess == best_k:
        print("  Your eyes agree with the computer.")
    else:
        print("  Your eyes and the computer disagree: "
              "groups that overlap are hard to count by eye.")

    all_k = [1] + K_RANGE
    session.save(plot_elbow_marked(all_k, [inertias[k] for k in all_k], bend_k,
                                   f"Elbow curve: inertia stops falling fast after k = {bend_k}"),
                 "elbow", f"inertia against k, dashed line at the bend k = {bend_k}")
    session.save(plot_silhouette_bars(K_RANGE, list(table["silhouette"]), best_k,
                                      f"Silhouette is highest at k = {best_k} ({best_sil:.3f})"),
                 "silhouette", f"silhouette for each k; the orange bar is the best "
                 f"k = {best_k} ({best_sil:.3f})")
    labels, centroids = sklearn_kmeans(X, best_k, random_state=session.seed)
    title = f"k-means finds {best_k} clusters (silhouette {best_sil:.3f})"
    session.save(plot_clusters_legend(X, labels, centroids, title), f"clusters_k{best_k}",
                 f"the {best_k} clusters found (silhouette {best_sil:.3f}), centres as hexagons")
    p = purity(labels, session.data["true_cluster"].to_numpy())
    print(f"\n  Matching the found clusters with the true groups: purity {p:.0%}"
          " (share of points put with their own group).")

    print("\n  Now analyse the clusters yourself with cluster_maker.data_analyser.")
    print("  Each cluster's average position and spread (mean, std) tell you where it sits "
          "and how wide it is:")
    clustered = session.data.assign(cluster=labels)
    print(cluster_summary(clustered, best_k).to_string())
    print("  A correlation near 0 inside every cluster means the groups are round blobs, which is")
    print("  exactly the shape k-means is built for.")
    session.save(plot_distributions(clustered, best_k), "cluster_distributions",
                 f"histograms of x and y for each of the {best_k} clusters, "
                 "with each cluster's mean")
    session.last_clustered = clustered
    session.record("B guess", f"guess {guess}",
                   f"silhouette best k = {best_k}, elbow k = {bend_k}, true {session.n_groups}")


def lesson_units(session: Session) -> None:
    """Menu 4 (lesson C): one feature in metres, one in millimetres, with and without scaling."""
    print("\n=== C. The units trap ===")
    print("Two groups differ only in x, measured in metres. The second feature y is pure noise,")
    print("but recorded in millimetres, so its numbers are about 1000 times bigger.")
    print("k-means measures distance, so big numbers dominate unless every feature is put "
          "on the same scale.")
    prediction = session.ask_choice("Which will find the two groups: raw, standardised or both?",
                                    "both", ["raw", "standardised", "both"])
    seed_df = define_dataframe_structure([{"name": "x", "reps": [-3.0, 3.0]},
                                          {"name": "y", "reps": [0.0, 0.0]}])
    data = simulate_data(seed_df, n_points=300, cluster_std=1.0, random_state=session.seed)
    data["y"] = data["y"] * 1000.0
    X_raw = data[FEATURES].to_numpy()
    X_std = standardise_features(X_raw)
    true = data["true_cluster"].to_numpy()
    labels_raw, centres_raw = sklearn_kmeans(X_raw, 2, random_state=session.seed)
    labels_std, centres_std = sklearn_kmeans(X_std, 2, random_state=session.seed)
    p_raw, p_std = purity(labels_raw, true), purity(labels_std, true)
    print(f"\n  {'version':<13} {'purity':>7}")
    print(f"  {'raw':<13} {p_raw:>7.0%}")
    print(f"  {'standardised':<13} {p_std:>7.0%}")
    winner = "standardised" if p_std > p_raw + 0.05 else "both"
    print(f"\n  You predicted '{prediction}'. Answer: '{winner}'.")
    print(f"  Raw k-means cut along y (the millimetre noise): only {p_raw:.0%} of points are "
          "with their own group.")
    print("  After cluster_maker.preprocessing.standardise_features every feature has spread 1,")
    print(f"  so x counts as much as y and {p_std:.0%} of points are with their own group.")
    panels = [("Raw", X_raw, labels_raw, centres_raw, p_raw, "x (metres)", "y (millimetres)"),
              ("Standardised", X_std, labels_std, centres_std, p_std,
               "x (standardised)", "y (standardised)")]
    session.save(plot_units(panels, p_raw, p_std), "units_trap",
                 f"raw split, a horizontal cut along y ({p_raw:.0%} right), "
                 f"against standardised split ({p_std:.0%} right)")
    session.record("C units", f"predicted {prediction}",
                   f"raw {p_raw:.0%}, standardised {p_std:.0%}")


def lesson_report(session: Session) -> None:
    """Menu 5 (lesson D): write the session log and the clustered data to files."""
    print("\n=== D. Take-away report ===")
    if not session.log:
        print("  Nothing to report yet: try a lesson first.")
        return
    report_path = os.path.join(OUTPUT_DIR, "session_report.txt")
    export_formatted(pd.DataFrame(session.log), report_path)
    session.saved.append(("session_report.txt",
                          "your choices and what happened, one line per lesson"))
    print(f"  Report written with cluster_maker.data_exporter.export_formatted: {report_path}")
    if session.last_clustered is not None:
        csv_path = os.path.join(OUTPUT_DIR, "clustered_data.csv")
        export_to_csv(session.last_clustered, csv_path)
        session.saved.append(("clustered_data.csv",
                              "the points with their true group and found cluster"))
        print(f"  Clustered data written with export_to_csv: {csv_path}")


def clear_previous_images() -> None:
    """Offer to delete PNGs left by earlier runs (keyboard runs only; anything but yes keeps)."""
    images = [name for name in os.listdir(OUTPUT_DIR) if name.endswith(".png")]
    print(f"\nFound {len(images)} image(s) from earlier runs in {OUTPUT_DIR}.")
    try:
        answer = input("Delete the images from earlier runs before starting? (yes/no) [no]: ")
    except EOFError:
        answer = ""
        print()  # end of input counts as no; finish the prompt line
    if answer.strip().lower() not in ("y", "yes"):
        print("  Keeping them; new figures with the same names will replace them.")
    elif not images:
        print("  No images to delete: the folder has no figures from earlier runs.")
    else:
        for name in images:
            os.remove(os.path.join(OUTPUT_DIR, name))
        print(f"  Deleted {len(images)} image(s); this session starts with a clean folder.")


def finish(session: Session) -> None:
    """Print what was learned, how the demo uses cluster_maker, and every file saved."""
    print("\n=== What you learned ===")
    print("  - Clustering finds groups in data without being told the answer.")
    print("  - k-means alternates 'nearest centre' and 'move centre to the middle' "
          "until nothing changes.")
    print("  - The silhouette and the elbow are two independent checks "
          "of how many groups there are.")
    print("  - Features must be on the same scale, "
          "or the one with the biggest numbers decides everything.")
    print("\n=== How this demo was built from cluster_maker ===")
    print("  datasets            dataframe_builder.define_dataframe_structure, simulate_data")
    print("  summary tables      data_analyser.calculate_descriptive_statistics, "
          "calculate_correlation")
    print("  step-by-step k-means algorithms.init_centroids, assign_clusters, update_centroids")
    print("  final clusters      algorithms.sklearn_kmeans")
    print("  checks on k         evaluation.compute_inertia, silhouette_score_sklearn, "
          "elbow_curve")
    print("  standardising       preprocessing.standardise_features")
    print("  figures             plotting_clustered.plot_clusters_2d, plot_elbow "
          "(others drawn in this script)")
    print("  files               data_exporter.export_formatted, export_to_csv")
    print(f"\nFiles saved (in {OUTPUT_DIR}):")
    for name, meaning in session.saved:
        print(f"  {name:<28} {meaning}")
    print("\nDemo finished.")


MENU = [
    ("1", "Make a dataset (choose the groups and how spread out they are)", lesson_dataset),
    ("2", "A. Watch k-means think, step by step", lesson_steps),
    ("3", "B. Guess the number of groups, check it, analyse the clusters", lesson_guess),
    ("4", "C. The units trap: why we standardise", lesson_units),
    ("5", "D. Save a take-away report", lesson_report),
]
EPILOG = """examples (run from the project root):
  python demo/interactive_demo.py                             menu, you type the answers
  python demo/interactive_demo.py --tour                      every lesson, no typing
  python demo/interactive_demo.py --groups 5 --spread loose   start with your own dataset
  "1","5","loose","3","4","0" | python demo/interactive_demo.py   answers (PowerShell)
  printf "1\\n5\\nloose\\n3\\n4\\n0\\n" | python demo/interactive_demo.py   (Git Bash)
figures and files are saved in demo_output/interactive_demo/"""


def main(args: List[str]) -> None:
    """Run the interactive menu, or the scripted tour when asked or when there is no keyboard."""
    parser = argparse.ArgumentParser(
        description="Interactive introduction to clustering with cluster_maker.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG)
    parser.add_argument("--tour", action="store_true",
                        help="run every lesson with scripted answers")
    parser.add_argument("--groups", type=int, default=None,
                        help="start with a dataset of this many groups (2-6)")
    parser.add_argument("--spread", choices=sorted(SPREADS), default="medium",
                        help="spread of the starting dataset")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    options = parser.parse_args(args)
    if options.groups is not None and not 2 <= options.groups <= 6:
        parser.error(f"--groups must be between 2 and 6, got {options.groups}")

    session = Session(iter(TOUR_ANSWERS) if options.tour else None, options.seed)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 72)
    print("  How does a computer find groups? An interactive demo of cluster_maker")
    print("=" * 72)
    print("Clustering means sorting points into groups of similar points, without being told")
    print("the groups in advance. You will make data, guess, and see what the computer finds.")
    print(f"Figures and files are saved in {OUTPUT_DIR}: open them as the demo tells you.")
    if options.tour:
        print("Running the scripted tour "
              "(use a terminal without --tour to make your own choices).")
    else:
        print("Tip: 'python demo/interactive_demo.py --tour' runs every lesson without typing;")
        print("     '--groups 5 --spread loose --seed 7' starts with your own dataset; "
              "'--help' lists all options.")
        if sys.stdin.isatty():
            clear_previous_images()
    if options.groups is not None:
        session.set_data(options.groups, options.spread)
        print(f"Starting dataset: {options.groups} {options.spread} groups "
              f"(seed {options.seed}).")

    actions = {key: action for key, _, action in MENU}
    try:
        while True:
            print("\nMenu:")
            for key, text, _ in MENU:
                print(f"  {key}  {text}")
            print("  0  Finish")
            choice = session.ask("Choose a number", "0")
            if choice == "0":
                break
            if choice in actions:
                actions[choice](session)
            else:
                print(f"  '{choice}' is not on the menu. Type one of 0-{len(MENU)}.")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped by the user.")
    finish(session)


if __name__ == "__main__":
    main(sys.argv[1:])
