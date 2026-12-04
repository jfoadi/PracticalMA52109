###
## cluster_maker: dispersion experiment (Task 4)
## Evgenii Kondratenko - University of Bath
## December 2026
###
"""
Simulate three 2-D Gaussian clusters at increasing standard deviation, cluster
each dataset with the package K-means and measure the convex-hull area of each
cluster. Reports how area scales with dispersion (about std^2 while clusters are
separated) and where K-means stops recovering the true clusters.

Usage (from the project root):
    python demo/cluster_experiment.py
"""
from __future__ import annotations

import os
from itertools import permutations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError

from cluster_maker import (define_dataframe_structure, simulate_data, kmeans,
                           compute_inertia, export_to_csv)

OUTPUT_DIR = os.path.join("demo_output", "cluster_experiment")
SHOWN_DIR = OUTPUT_DIR.replace(os.sep, "/")
CENTRES = [(0.0, 0.0), (10.0, 0.0), (5.0, 8.660)]  # equilateral triangle, side 10
N_POINTS = 300
K = 3
STD_VALUES = np.linspace(0.25, 5.0, 20)
N_REPEATS = 10
N_RESTARTS = 5
RANDOM_STATE = 42
THRESHOLD = 0.95  # agreement separating "separated" from "overlapping" clusters


# ---------------------------------------------------------------- computation
def best_kmeans(X: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Run the package K-means from N_RESTARTS seeds and keep the lowest inertia.

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
    k : int
        Number of clusters.
    seed : int
        Base seed; restart ``i`` uses ``seed + i``.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, 2)
    """
    # The manual K-means has a single random start and can stop in a poor local minimum.
    runs = [kmeans(X, k, random_state=seed + i) for i in range(N_RESTARTS)]
    return min(runs, key=lambda run: compute_inertia(X, run[0], run[1]))


def hull_areas(X: np.ndarray, labels: np.ndarray) -> list[float]:
    """Convex-hull area of each cluster (0.0 if < 3 points or collinear).

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
    labels : ndarray of shape (n_samples,)

    Returns
    -------
    list of float
    """
    areas = []
    for label in np.unique(labels):
        points = X[labels == label]
        try:
            # In 2-D, ConvexHull.volume is the area (ConvexHull.area is the perimeter).
            areas.append(float(ConvexHull(points).volume) if len(points) >= 3 else 0.0)
        except QhullError:
            areas.append(0.0)
    return areas


def label_agreement(truth: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Fraction of points labelled as in ``truth``, under the best relabelling.

    Parameters
    ----------
    truth, labels : ndarray of shape (n_samples,)
    k : int

    Returns
    -------
    float
        Agreement in [0, 1] (all k! label permutations are tried).
    """
    return max(float(np.mean(np.array(p)[labels] == truth))
               for p in permutations(range(k)))


def run_experiment(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Simulate, cluster and measure every (std, repeat) pair.

    Parameters
    ----------
    seed_df : pandas.DataFrame
        Cluster centres.

    Returns
    -------
    pandas.DataFrame
        One row per run: std, kmeans_area, true_area, agreement.
    """
    rows = []
    for i, std in enumerate(STD_VALUES):
        for r in range(N_REPEATS):
            seed = RANDOM_STATE + 1000 * i + r  # independent, reproducible per run
            data = simulate_data(seed_df, N_POINTS, float(std), random_state=seed)
            X, truth = data[["x", "y"]].to_numpy(), data["true_cluster"].to_numpy()
            labels, _ = best_kmeans(X, K, seed)
            rows.append({"std": std,
                         "kmeans_area": np.mean(hull_areas(X, labels)),
                         "true_area": np.mean(hull_areas(X, truth)),
                         "agreement": label_agreement(truth, labels, K)})
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate runs per std: mean/sd K-means area, true area, area/std^2, agreement.

    Parameters
    ----------
    runs : pandas.DataFrame
        Output of ``run_experiment``.

    Returns
    -------
    pandas.DataFrame
    """
    summary = runs.groupby("std").agg(
        kmeans_area_mean=("kmeans_area", "mean"), kmeans_area_sd=("kmeans_area", "std"),
        true_area_mean=("true_area", "mean"), agreement_mean=("agreement", "mean"),
    ).reset_index()
    summary["area_over_std2"] = summary["kmeans_area_mean"] / summary["std"] ** 2
    return summary


def loglog_fit(subset: pd.DataFrame) -> tuple[float, float] | None:
    """Fit log(area) = slope * log(std) + intercept; None if fewer than 2 points.

    Parameters
    ----------
    subset : pandas.DataFrame
        Rows of the per-std summary.

    Returns
    -------
    (slope, intercept) or None
    """
    if len(subset) < 2:
        return None
    slope, intercept = np.polyfit(np.log(subset["std"]),
                                  np.log(subset["kmeans_area_mean"]), 1)
    return float(slope), float(intercept)


# --------------------------------------------------------------- presentation
def print_header(title: str) -> None:
    """Print ``title`` between two rules of '=' characters."""
    print("=" * 64 + "\n" + title + "\n" + "=" * 64)


def save_figure(fig: plt.Figure, path: str) -> None:
    """Save ``fig`` to ``path`` at 150 dpi and close it."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_examples(seed_df: pd.DataFrame, stds: list[float], path: str) -> None:
    """One dataset per std, coloured by K-means cluster, with hull outlines."""
    fig, axes = plt.subplots(1, len(stds), figsize=(16, 5))
    shown = []
    for ax, std in zip(axes, stds):
        data = simulate_data(seed_df, N_POINTS, std, random_state=RANDOM_STATE)
        X = data[["x", "y"]].to_numpy()
        labels, centroids = best_kmeans(X, K, RANDOM_STATE)
        for c in range(K):
            pts, colour = X[labels == c], plt.cm.tab10(c)
            ax.scatter(pts[:, 0], pts[:, 1], s=25, alpha=0.7, color=colour, label=f"Cluster {c}")
            vertices = ConvexHull(pts).vertices
            loop = np.append(vertices, vertices[0])  # close the outline
            ax.plot(pts[loop, 0], pts[loop, 1], color=colour, lw=1.5)
        ax.scatter(centroids[:, 0], centroids[:, 1], marker="x", s=80, color="black",
                   label="Centroid")
        shown.append(np.mean(hull_areas(X, labels)))
        ax.set(title=f"std = {std:.2f}: mean hull area {shown[-1]:.2f}", xlabel="x", ylabel="y")
        ax.set_aspect("equal")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=K + 1, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Example datasets: mean cluster hull area {shown[0]:.2f} at std {stds[0]:.2f}, "
                 f"{shown[-1]:.2f} at std {stds[-1]:.2f}")
    save_figure(fig, path)


def plot_area(summary: pd.DataFrame, c_fit: float | None, growth: float, path: str) -> None:
    """Mean hull area (± sd) vs std, true-cluster area and the c*std^2 reference."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(summary["std"], summary["kmeans_area_mean"], yerr=summary["kmeans_area_sd"],
                fmt="o-", ms=5, alpha=0.7, capsize=3, label="K-means clusters (mean ± sd)")
    ax.plot(summary["std"], summary["true_area_mean"], "s-", ms=5, alpha=0.7,
            label="True clusters (mean)")
    if c_fit is not None:
        grid = np.linspace(summary["std"].min(), summary["std"].max(), 100)
        ax.plot(grid, c_fit * grid ** 2, "k--", lw=1,
                label=f"{c_fit:.2f} × std² (fitted on separated range)")
    ax.set(title=f"Mean cluster hull area rises {growth:.0f}-fold over the std range",
           xlabel="Cluster standard deviation (dispersion)",
           ylabel="Mean convex-hull area per cluster")
    ax.legend()
    save_figure(fig, path)


def plot_loglog(summary: pd.DataFrame, fits: dict, path: str) -> None:
    """Log-log area vs std with the fitted power law of each regime."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(summary["std"], summary["kmeans_area_mean"], "o", ms=5, alpha=0.7,
              label="K-means mean hull area")
    parts = []
    for (name, (subset, fit)), style in zip(fits.items(), ["--", ":"]):
        if fit is not None:
            grid = np.linspace(subset["std"].min(), subset["std"].max(), 50)
            ax.loglog(grid, np.exp(fit[1]) * grid ** fit[0], "k" + style, lw=1.5,
                      label=f"{name} fit: slope {fit[0]:.2f}")
            parts.append(f"{name.lower()} {fit[0]:.2f}")
    ax.set(title="Area ∝ std^slope; slope " + ", ".join(parts),
           xlabel="Cluster standard deviation (log scale)",
           ylabel="Mean convex-hull area per cluster (log scale)")
    # Plain-number ticks read more easily than powers of ten over this short range.
    ax.minorticks_off()
    for axis, values in ((ax.xaxis, summary["std"]), (ax.yaxis, summary["kmeans_area_mean"])):
        ticks = [t for t in (0.25, 0.5, 1, 2, 3, 5, 10, 30, 100, 300, 1000)
                 if values.min() <= t <= values.max()]
        axis.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    ax.legend()
    save_figure(fig, path)


def plot_agreement(summary: pd.DataFrame, crossing: float | None, path: str) -> None:
    """Agreement with the true labels vs std, with the threshold line."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(summary["std"], summary["agreement_mean"], "o-", ms=5, alpha=0.7,
            label="Mean agreement with true clusters")
    ax.axhline(THRESHOLD, color="grey", ls="--", label=f"Threshold {THRESHOLD:.2f}")
    title = f"K-means agreement stays above {THRESHOLD:.0%} for every std"
    if crossing is not None:
        ax.axvline(crossing, color="tab:orange", ls="--",
                   label=f"First below threshold: std = {crossing:.2f}")
        title = f"K-means agreement first falls below {THRESHOLD:.0%} at std = {crossing:.2f}"
    ax.set(ylim=(0, 1.05), title=title, xlabel="Cluster standard deviation (dispersion)",
           ylabel="Label agreement (fraction of points)")
    ax.legend(loc="lower left")
    save_figure(fig, path)


def main() -> None:
    """Run the experiment, print the findings and save the figures and CSV."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print_header("Experiment: dispersion vs convex-hull area of K-means clusters")
    print(f"Centres            : {CENTRES} (equilateral triangle, side 10)")
    print(f"Points per dataset : {N_POINTS}, clustered with K-means, k = {K}")
    print(f"Std values         : {len(STD_VALUES)}, from {STD_VALUES[0]:.2f} to {STD_VALUES[-1]:.2f}")
    print(f"Repeats per std    : {N_REPEATS} (best of {N_RESTARTS} K-means restarts each)")
    print(f"Output folder      : {SHOWN_DIR}")

    print_header("Step 1: running the experiment")
    seed_df = define_dataframe_structure([{"name": "x", "reps": [c[0] for c in CENTRES]},
                                          {"name": "y", "reps": [c[1] for c in CENTRES]}])
    summary = summarise(run_experiment(seed_df))
    table = pd.DataFrame({"std": summary["std"].round(2),
                          "area (k-means)": summary["kmeans_area_mean"].round(2),
                          "sd": summary["kmeans_area_sd"].round(2),
                          "area (true)": summary["true_area_mean"].round(2),
                          "area/std^2": summary["area_over_std2"].round(2),
                          "agreement": summary["agreement_mean"].round(3)})
    print(table.to_string(index=False))

    print_header("Step 2: how area scales with dispersion")
    separated = summary[summary["agreement_mean"] >= THRESHOLD]
    overlapping = summary[summary["agreement_mean"] < THRESHOLD]
    fits = {"Separated": (separated, loglog_fit(separated)),
            "Overlapping": (overlapping, loglog_fit(overlapping))}
    for name, (subset, fit) in fits.items():
        if fit is None:
            print(f"{name:<12}: fewer than 2 std values, slope not fitted")
        else:
            print(f"{name:<12}: std {subset['std'].min():.2f}-{subset['std'].max():.2f} "
                  f"({len(subset)} values) -> log-log slope {fit[0]:.2f}")
    crossing = float(overlapping["std"].iloc[0]) if len(overlapping) else None
    print(f"Agreement first falls below {THRESHOLD} at std = {crossing:.2f}"
          if crossing is not None else f"Agreement never falls below {THRESHOLD}")
    # Least-squares c in area = c * std^2 over the separated range.
    c_fit = (float((separated["kmeans_area_mean"] * separated["std"] ** 2).sum()
                   / (separated["std"] ** 4).sum()) if len(separated) else None)

    first, last = summary.iloc[0], summary.iloc[-1]
    growth = last["kmeans_area_mean"] / first["kmeans_area_mean"]
    gap = 100 * (last["kmeans_area_mean"] - last["true_area_mean"]) / last["true_area_mean"]
    sep_fit, over_fit = fits["Separated"][1], fits["Overlapping"][1]
    print_header("Conclusion")
    print(f"Cluster hull area grows {growth:.0f}-fold with dispersion; once the clusters overlap, "
          "K-means areas\n"
          + ("fall behind the true-cluster areas, because K-means splits the shared region "
             "between clusters." if gap < 0 else "keep pace with the true-cluster areas."))
    print(f"  - Area grows {growth:.0f}-fold from std = {first['std']:.2f} to {last['std']:.2f}.")
    print("  - Log-log slope while separated: "
          + (f"{sep_fit[0]:.2f} (a slope of 2 means area ~ std^2)" if sep_fit else "not fitted")
          + (f"; once they overlap: {over_fit[0]:.2f}." if over_fit else "."))
    print(f"  - Agreement falls below {THRESHOLD:.0%} at std = {crossing:.2f}; "
          if crossing is not None else f"  - Agreement never falls below {THRESHOLD:.0%}; ",
          end="")
    print(f"area/std^2 drops from {first['area_over_std2']:.2f} to {last['area_over_std2']:.2f}.")
    print(f"  - At std = {last['std']:.2f}, K-means areas are {abs(gap):.1f}% "
          f"{'below' if gap < 0 else 'above'} the true-cluster areas "
          f"(agreement {last['agreement_mean']:.3f}).")

    examples = [float(STD_VALUES[0]), float(STD_VALUES[len(STD_VALUES) // 2]),
                float(STD_VALUES[-1])]
    plot_examples(seed_df, examples, os.path.join(OUTPUT_DIR, "01_examples.png"))
    plot_area(summary, c_fit, growth, os.path.join(OUTPUT_DIR, "02_area_vs_dispersion.png"))
    plot_loglog(summary, fits, os.path.join(OUTPUT_DIR, "03_loglog_slope.png"))
    plot_agreement(summary, crossing, os.path.join(OUTPUT_DIR, "04_agreement.png"))
    export_to_csv(summary.round(4), os.path.join(OUTPUT_DIR, "results.csv"))

    print_header(f"Figures produced (in {SHOWN_DIR}):")
    print(f"  {'01_examples.png':<28} example datasets at std {examples[0]:.2f}, "
          f"{examples[1]:.2f}, {examples[2]:.2f} with K-means hulls")
    print(f"  {'02_area_vs_dispersion.png':<28} mean hull area vs std ({growth:.0f}-fold rise), "
          f"true areas, c*std^2 curve")
    print(f"  {'03_loglog_slope.png':<28} log-log fit, separated slope "
          + (f"{sep_fit[0]:.2f}" if sep_fit else "not fitted")
          + (f", overlapping slope {over_fit[0]:.2f}" if over_fit else ""))
    print(f"  {'04_agreement.png':<28} agreement vs std, "
          + (f"below {THRESHOLD} from std = {crossing:.2f}" if crossing is not None
             else f"never below {THRESHOLD}"))
    print("Other outputs:")
    print(f"  {'results.csv':<28} per-std summary table ({len(summary)} rows)")


if __name__ == "__main__":
    main()
