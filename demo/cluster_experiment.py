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
from matplotlib.patches import Rectangle
from scipy.spatial import ConvexHull, QhullError

from cluster_maker import (define_dataframe_structure, simulate_data, kmeans,
                           compute_inertia, export_to_csv)

OUTPUT_DIR = os.path.join("demo_output", "cluster_experiment")
SEPARATION = 10.0  # distance between neighbouring cluster centres
CENTRES = [(0.0, 0.0), (SEPARATION, 0.0), (SEPARATION / 2, 8.660)]  # equilateral triangle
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
        if len(points) < 3:
            areas.append(0.0)
            continue
        try:
            # In 2-D, ConvexHull.volume is the area (ConvexHull.area is the perimeter).
            areas.append(float(ConvexHull(points).volume))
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
            X = data[["x", "y"]].to_numpy()
            truth = data["true_cluster"].to_numpy()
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


def describe_slope(slope: float) -> str:
    """Plain-language meaning of a log-log slope (2 = area proportional to std^2).

    Parameters
    ----------
    slope : float

    Returns
    -------
    str
    """
    if abs(slope - 2) < 0.15:
        return "close to 2: the clusters keep their shape and only get bigger"
    if slope < 2:
        return "below 2: neighbouring K-means clusters cut each other off"
    return "above 2: areas grow faster than pure scaling"


# --------------------------------------------------------------- presentation
def print_header(title: str) -> None:
    """Print ``title`` between two rules of '=' characters."""
    print("=" * 64 + "\n" + title + "\n" + "=" * 64)


def save_figure(fig: plt.Figure, path: str) -> None:
    """Save ``fig`` to ``path`` at 150 dpi and close it."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def set_plain_ticks(axis, ticks: list[float]) -> None:
    """Label a log-scale axis with plain numbers instead of powers of ten."""
    axis.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    axis.set_minor_locator(plt.NullLocator())


def plot_examples(seed_df: pd.DataFrame, stds: list[float], path: str) -> list[float]:
    """One dataset per std, coloured by K-means cluster, with hull outlines.

    Parameters
    ----------
    seed_df : pandas.DataFrame
        Cluster centres.
    stds : list of float
        One panel per standard deviation.
    path : str
        Output PNG path.

    Returns
    -------
    list of float
        Mean hull area of each example dataset.
    """
    fig, axes = plt.subplots(1, len(stds), figsize=(16, 5))
    shown = []
    for ax, std in zip(axes, stds):
        data = simulate_data(seed_df, N_POINTS, std, random_state=RANDOM_STATE)
        X = data[["x", "y"]].to_numpy()
        labels, centroids = best_kmeans(X, K, RANDOM_STATE)
        for c in range(K):
            pts, colour = X[labels == c], plt.cm.tab10(c)
            ax.scatter(pts[:, 0], pts[:, 1], s=25, alpha=0.7, color=colour, label=f"Cluster {c}")
            if len(pts) >= 3:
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
    return shown


def plot_area(summary: pd.DataFrame, c_fit: float | None, growth: float, path: str) -> None:
    """Mean hull area (± sd) vs std, true-cluster area and the c*std^2 reference.

    Parameters
    ----------
    summary : pandas.DataFrame
        Per-std summary.
    c_fit : float or None
        Coefficient of the c * std^2 curve fitted on the separated range.
    growth : float
        Ratio of the last to the first mean area (used in the title).
    path : str
        Output PNG path.
    """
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


def draw_loglog_panel(ax, summary: pd.DataFrame, fits: list, crossing: float | None,
                      window: tuple[float, float], extend: bool) -> None:
    """Draw mean area vs std on log-log axes over ``window`` with fits and slope-2 line.

    Parameters
    ----------
    ax : matplotlib Axes
    summary : pandas.DataFrame
        Per-std summary.
    fits : list of (name, colour, subset, (slope, intercept))
        Fitted power laws, drawn solid over their own std range.
    crossing : float or None
        First std with agreement below THRESHOLD; the overlap region is shaded from here.
    window : (float, float)
        Range of std shown.
    extend : bool
        If True, also draw each fit dashed beyond its own range (used in the zoom).
    """
    shown = summary[(summary["std"] >= window[0]) & (summary["std"] <= window[1])]
    grid = np.linspace(window[0], window[1], 100)
    first = summary.iloc[0]
    ax.loglog(grid, first["kmeans_area_mean"] * (grid / first["std"]) ** 2, color="grey",
              ls=":", lw=1.5, label="slope 2: area ∝ std² (pure scaling)")
    for name, colour, subset, (slope, intercept) in fits:
        inside = (grid >= subset["std"].min()) & (grid <= subset["std"].max())
        line = np.exp(intercept) * grid ** slope
        ax.loglog(grid[inside], line[inside], color=colour, lw=1.5,
                  label=f"{name} fit: slope {slope:.2f}")
        if extend:
            ax.loglog(grid, np.where(inside, np.nan, line), color=colour, lw=1, ls="--")
    ax.errorbar(shown["std"], shown["kmeans_area_mean"], yerr=shown["kmeans_area_sd"],
                fmt="o", ms=5, alpha=0.7, capsize=3, color="black",
                label="K-means mean hull area (± sd)")
    if crossing is not None:
        ax.axvspan(crossing, window[1], color="tab:orange", alpha=0.12,
                   label=f"clusters overlap (agreement < {THRESHOLD:.0%})")
    ax.set_xlim(window)
    ax.set(xlabel="Cluster standard deviation (log scale)",
           ylabel="Mean hull area (log scale)")


def plot_loglog(summary: pd.DataFrame, sep_fit: tuple | None, over_fit: tuple | None,
                separated: pd.DataFrame, overlapping: pd.DataFrame,
                crossing: float | None, path: str) -> None:
    """Log-log area vs std: full range on the left, zoom on the change of slope on the right.

    Parameters
    ----------
    summary : pandas.DataFrame
        Per-std summary.
    sep_fit, over_fit : (slope, intercept) or None
        Power-law fits on the separated and overlapping ranges.
    separated, overlapping : pandas.DataFrame
        Rows of the summary in each regime.
    crossing : float or None
        First std with agreement below THRESHOLD.
    path : str
        Output PNG path.
    """
    fits = [(name, colour, subset, fit) for name, colour, subset, fit in
            (("Separated", "tab:blue", separated, sep_fit),
             ("Overlapping", "tab:red", overlapping, over_fit)) if fit is not None]
    full = (summary["std"].min() * 0.9, summary["std"].max() * 1.1)
    if crossing is None:
        fig, ax = plt.subplots(figsize=(8, 6))
        draw_loglog_panel(ax, summary, fits, None, full, extend=False)
        ax.legend()
        ax.set_title("Mean hull area against std (log-log)")
        save_figure(fig, path)
        return

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(12, 5))
    draw_loglog_panel(ax_full, summary, fits, crossing, full, extend=False)
    ax_full.set_ylim(summary["kmeans_area_mean"].min() * 0.7, summary["kmeans_area_mean"].max() * 1.4)
    zoom = (max(crossing - 1.0, summary["std"].min()), min(crossing + 1.0, summary["std"].max()))
    draw_loglog_panel(ax_zoom, summary, fits, crossing, zoom, extend=True)

    inside = summary[(summary["std"] >= zoom[0]) & (summary["std"] <= zoom[1])]
    y_low = (inside["kmeans_area_mean"] - inside["kmeans_area_sd"]).min() * 0.9
    y_high = (inside["kmeans_area_mean"] + inside["kmeans_area_sd"]).max() * 1.1
    ax_zoom.set_ylim(y_low, y_high)
    ax_zoom.axvline(crossing, color="tab:orange", ls="--", lw=1)
    ax_full.add_patch(Rectangle((zoom[0], y_low), zoom[1] - zoom[0], y_high - y_low,
                                fill=False, ec="grey", lw=1))
    ax_full.set_title("Full range (grey box = zoomed region)")
    ax_zoom.set_title(f"Zoom on the change at std = {crossing:.2f} (dashed = fits extended)")

    set_plain_ticks(ax_full.xaxis, [t for t in (0.25, 0.5, 1, 2, 3, 5) if full[0] <= t <= full[1]])
    set_plain_ticks(ax_full.yaxis, [t for t in (1, 3, 10, 30, 100, 300)
                                    if summary["kmeans_area_mean"].min() * 0.8 <= t
                                    <= summary["kmeans_area_mean"].max() * 1.2])
    set_plain_ticks(ax_zoom.xaxis, [float(s) for s in inside["std"].iloc[::2]])
    set_plain_ticks(ax_zoom.yaxis, [float(v) for v in np.round(np.geomspace(y_low, y_high, 5), -1)])

    handles, names = ax_full.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    parts = [f"std^{fit[0]:.2f} while clusters are separated" if name == "Separated"
             else f"std^{fit[0]:.2f} once they overlap" for name, _, _, fit in fits]
    fig.suptitle("Area grows like " + ", ".join(parts))
    fig.tight_layout()
    save_figure(fig, path)


def plot_agreement(summary: pd.DataFrame, crossing: float | None, path: str) -> None:
    """Agreement with the true labels vs std, with the threshold line.

    Parameters
    ----------
    summary : pandas.DataFrame
        Per-std summary.
    crossing : float or None
        First std with agreement below THRESHOLD (marked with a vertical line).
    path : str
        Output PNG path.
    """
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


def print_intro() -> None:
    """Print the question, the method and the expected result in plain words."""
    print_header("What this experiment asks")
    print("If the points of each cluster are spread more widely (larger standard deviation,\n"
          "'std'), how much larger is the region that each K-means cluster covers?\n")
    print("How it is measured:")
    print(f"  - {K} groups of points are simulated around fixed centres {SEPARATION:g} apart, for "
          f"{len(STD_VALUES)} std values\n    ({N_REPEATS} datasets of {N_POINTS} points each).")
    print(f"  - K-means (k = {K}) labels the points; the area of a cluster is the area of its\n"
          "    convex hull, the smallest convex polygon that encloses all its points.")
    print("  - The same areas are measured for the true groups, as a reference.\n")
    print("What to expect:")
    print("  - Separated groups: spreading every point twice as far from its centre makes the\n"
          "    area 4 times larger, so area grows as std^2.")
    print("  - Overlapping groups: K-means must split the shared points between clusters, so its\n"
          "    clusters should grow more slowly than the true groups.")


def print_table(summary: pd.DataFrame, crossing: float | None) -> None:
    """Print the rounded per-std table, mark the crossing row and explain every column.

    Parameters
    ----------
    summary : pandas.DataFrame
        Per-std summary.
    crossing : float or None
        First std with agreement below THRESHOLD.
    """
    table = pd.DataFrame({"std": summary["std"].round(2),
                          "std/d": (summary["std"] / SEPARATION).round(2),
                          "area (k-means)": summary["kmeans_area_mean"].round(2),
                          "sd": summary["kmeans_area_sd"].round(2),
                          "area (true)": summary["true_area_mean"].round(2),
                          "area/std^2": summary["area_over_std2"].round(2),
                          "agreement": summary["agreement_mean"].round(3)})
    lines = table.to_string(index=False).split("\n")
    for i, line in enumerate(lines):
        if i > 0 and crossing is not None and np.isclose(summary["std"].iloc[i - 1], crossing):
            line += f"   <- agreement first below {THRESHOLD}"
        print(line)
    print("\nHow to read the table:")
    print("  std            spread of the points around each centre")
    print(f"  std/d          std divided by the distance between centres (d = {SEPARATION:g})")
    print(f"  area (k-means) mean convex-hull area per K-means cluster, over {N_REPEATS} datasets")
    print("  sd             variation of that area between the datasets")
    print("  area (true)    the same area for the true groups that generated the points")
    print("  area/std^2     stays constant while area grows as std^2")
    print("  agreement      fraction of points K-means puts with their true group (1.000 = all)")


def main() -> None:
    """Run the experiment, print the findings and save the figures and CSV."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print_header("Experiment: dispersion vs convex-hull area of K-means clusters")
    print(f"Centres            : {CENTRES} (equilateral triangle, side {SEPARATION:g})")
    print(f"Points per dataset : {N_POINTS}, clustered with K-means, k = {K}")
    print(f"Std values         : {len(STD_VALUES)}, from {STD_VALUES[0]:.2f} to {STD_VALUES[-1]:.2f}")
    print(f"Repeats per std    : {N_REPEATS} (best of {N_RESTARTS} K-means restarts each)")
    print(f"Output folder      : {OUTPUT_DIR}")
    print_intro()

    seed_df = define_dataframe_structure([{"name": "x", "reps": [c[0] for c in CENTRES]},
                                          {"name": "y", "reps": [c[1] for c in CENTRES]}])
    summary = summarise(run_experiment(seed_df))
    separated = summary[summary["agreement_mean"] >= THRESHOLD]
    overlapping = summary[summary["agreement_mean"] < THRESHOLD]
    sep_fit, over_fit = loglog_fit(separated), loglog_fit(overlapping)
    crossing = float(overlapping["std"].iloc[0]) if len(overlapping) else None
    # Least-squares c in area = c * std^2 over the separated range.
    c_fit = None
    if len(separated):
        c_fit = float((separated["kmeans_area_mean"] * separated["std"] ** 2).sum()
                      / (separated["std"] ** 4).sum())
    first, last = summary.iloc[0], summary.iloc[-1]
    growth = last["kmeans_area_mean"] / first["kmeans_area_mean"]
    gap = 100 * (last["kmeans_area_mean"] - last["true_area_mean"]) / last["true_area_mean"]
    perfect = summary[summary["agreement_mean"] > 0.9995]["std"]

    print_header("Step 1: area and agreement for each std")
    print_table(summary, crossing)

    print_header("Step 2: how area scales with dispersion")
    print("If area = c * std^p, then log(area) = log(c) + p * log(std): on log-log axes this is\n"
          "a straight line with slope p. p = 2 means doubling the spread multiplies the area by 4.\n")
    for name, subset, fit in (("Separated", separated, sep_fit),
                              ("Overlapping", overlapping, over_fit)):
        if fit is None:
            print(f"{name:<12}: fewer than 2 std values, slope not fitted")
            continue
        print(f"{name:<12}: std {subset['std'].min():.2f}-{subset['std'].max():.2f} "
              f"({len(subset)} values) -> slope {fit[0]:.2f}\n"
              f"              {describe_slope(fit[0])}")
    if crossing is not None:
        print(f"\nOverlap starts at std = {crossing:.2f}, i.e. std/d = {crossing / SEPARATION:.2f}: "
              "what matters is the spread\nrelative to the distance between centres, so clusters "
              "placed closer together overlap\nat a proportionally smaller spread.")
    else:
        print(f"\nAgreement never falls below {THRESHOLD}: the clusters stay separated.")

    print_header("Conclusion")
    print(f"Wider spread gives larger K-means clusters: the mean hull area grows {growth:.0f}-fold "
          f"from\nstd = {first['std']:.2f} to {last['std']:.2f}.")
    if sep_fit is not None:
        print(f"  - While the groups are separated, area follows std^2 (slope {sep_fit[0]:.2f}; "
              f"area/std^2 stays\n    between {separated['area_over_std2'].min():.2f} and "
              f"{separated['area_over_std2'].max():.2f}).")
    if crossing is not None:
        print(f"  - The groups start to overlap at std = {crossing:.2f} (std/d = "
              f"{crossing / SEPARATION:.2f}), where agreement falls below {THRESHOLD:.0%}.")
    if over_fit is not None:
        print(f"  - Once they overlap, K-means areas grow more slowly (slope {over_fit[0]:.2f}): "
              "K-means splits\n    the shared points between neighbouring clusters.")
    print(f"  - At std = {last['std']:.2f}, K-means areas are {abs(gap):.1f}% "
          f"{'below' if gap < 0 else 'above'} the true-group areas "
          f"(agreement {last['agreement_mean']:.3f}).")

    examples = [float(STD_VALUES[0]), float(STD_VALUES[len(STD_VALUES) // 2]),
                float(STD_VALUES[-1])]
    example_areas = plot_examples(seed_df, examples, os.path.join(OUTPUT_DIR, "01_examples.png"))
    plot_area(summary, c_fit, growth, os.path.join(OUTPUT_DIR, "02_area_vs_dispersion.png"))
    plot_loglog(summary, sep_fit, over_fit, separated, overlapping, crossing,
                os.path.join(OUTPUT_DIR, "03_loglog_slope.png"))
    plot_agreement(summary, crossing, os.path.join(OUTPUT_DIR, "04_agreement.png"))
    export_to_csv(summary.round(4), os.path.join(OUTPUT_DIR, "results.csv"))

    sep_text = f"{sep_fit[0]:.2f}" if sep_fit else "not fitted"
    over_text = f"{over_fit[0]:.2f}" if over_fit else "not fitted"
    cross_text = f"std {crossing:.2f}" if crossing is not None else "no std"
    figures = [
        ("01_examples.png",
         f"three example datasets (std {examples[0]:.2f}, {examples[1]:.2f}, {examples[2]:.2f}), "
         "points coloured by K-means cluster",
         "the outline around each cluster is its convex hull: the area being measured",
         f"hulls are small and far apart at std {examples[0]:.2f} (mean area "
         f"{example_areas[0]:.2f}) and touch at std {examples[2]:.2f} ({example_areas[-1]:.2f})"),
        ("02_area_vs_dispersion.png",
         "mean hull area against std: K-means (blue, +/- sd), true groups (orange)",
         "dashed curve = c * std^2 fitted while separated; the blue-orange gap is the area\n"
         "             K-means gives away to neighbouring clusters",
         f"blue follows the curve while separated, then falls {abs(gap):.1f}% below the true "
         f"area at std {last['std']:.2f}"),
        ("03_loglog_slope.png",
         "the same areas on log-log axes: full range (left) and a zoom on the change (right)",
         "a straight line means area = c * std^p with slope p; grey dotted line = slope 2",
         f"slope {sep_text} while separated, bending to {over_text} in the shaded overlap "
         f"region from {cross_text}"),
        ("04_agreement.png",
         "fraction of points K-means puts with their true group, against std",
         f"1.0 = every point correct; grey dashed line = {THRESHOLD:.0%}, orange line = first "
         "std below it",
         f"agreement is 1.000 up to std {perfect.max():.2f}, below {THRESHOLD:.0%} from "
         f"{cross_text}, {last['agreement_mean']:.3f} at std {last['std']:.2f}"),
    ]
    print_header(f"Figures produced (in {OUTPUT_DIR}):")
    for name, shows, read, finding in figures:
        print(f"  {name}")
        print(f"     shows : {shows}")
        print(f"     read  : {read}")
        print(f"     result: {finding}")
    print("Other outputs:")
    print(f"  results.csv    the per-std summary table ({len(summary)} rows)")


if __name__ == "__main__":
    main()
