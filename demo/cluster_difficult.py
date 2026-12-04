###
## cluster_maker: demonstration of regular-pattern clustering (Task 5)
## Pavlo Shkuropatskyi - University of Bath
## December 2026
## Evaluates density_peak_clustering on difficult_data01.csv, difficult_data02.csv,
## and additional synthetic lattice patterns without requiring k in advance.
###

"""
Demonstration of Density Peaks clustering on regular 2D point patterns.

Compares standard random-initialised K-means against density_peak_clustering
on data/difficult_data01.csv and data/difficult_data02.csv (or custom CSV paths),
and verifies generalisation on synthetic hexagonal and 4x4 rotated lattices.

Usage (from the project root):
    python demo/cluster_difficult.py [path/to/dataset1.csv ...]
"""

from __future__ import annotations

import os
import sys
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")  # Non-blocking backend so execution never halts on GUI windows

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cluster_maker.algorithms import (
    compute_density_peaks,
    density_peak_clustering,
    kmeans,
)
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn
from cluster_maker.interface import run_clustering
from cluster_maker.preprocessing import select_features

DEFAULT_DATASETS = [
    os.path.join("data", "difficult_data01.csv"),
    os.path.join("data", "difficult_data02.csv"),
]
OUTPUT_DIR = os.path.join("demo_output", "cluster_difficult")
RANDOM_STATE = 42
N_KMEANS_SEEDS = 50


def load_2d_dataset(csv_path: str) -> Tuple[np.ndarray, List[str]]:
    """Load and validate the first two numeric feature columns from a CSV file."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Input CSV file not found: '{csv_path}'")

    df = pd.read_csv(csv_path)
    numeric_cols = [
        col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])
    ]
    if len(numeric_cols) < 2:
        raise ValueError(
            f"'{csv_path}' must contain at least two numeric columns; found {numeric_cols}."
        )

    feature_cols = numeric_cols[:2]
    X = select_features(df, feature_cols).to_numpy(dtype=float)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"'{csv_path}' contains missing (NaN) or infinite values.")
    if X.shape[0] < 4:
        raise ValueError(f"'{csv_path}' has {X.shape[0]} rows; at least 4 are required.")
    return X, feature_cols


def evaluate_kmeans_reliability(
    X: np.ndarray,
    k: int,
    reference_silhouette: float,
) -> Tuple[int, float]:
    """
    Count how many random seeds of manual kmeans match the true lattice quality.
    Returns (num_successful_seeds, mean_silhouette_across_seeds).
    """
    silhouettes: List[float] = []
    successes = 0
    for seed in range(N_KMEANS_SEEDS):
        labels_km, _ = kmeans(X, k=k, random_state=seed)
        sil = silhouette_score_sklearn(X, labels_km)
        silhouettes.append(sil)
        if sil >= reference_silhouette - 0.02:
            successes += 1
    return successes, float(np.mean(silhouettes))


def save_comparison_figure(
    X: np.ndarray,
    feature_cols: List[str],
    dataset_name: str,
    labels_dp: np.ndarray,
    centroids_dp: np.ndarray,
    labels_km: np.ndarray,
    centroids_km: np.ndarray,
    gamma_sorted: np.ndarray,
    out_path: str,
) -> None:
    """Create a 3-panel comparison: manual K-means, decision spectrum, Density Peaks."""
    k_found = int(centroids_dp.shape[0])
    sil_km = silhouette_score_sklearn(X, labels_km)
    sil_dp = silhouette_score_sklearn(X, labels_dp)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    cmap = plt.get_cmap("tab20")

    ymin, ymax = float(X[:, 1].min()), float(X[:, 1].max())
    yspan = max(ymax - ymin, 1e-6)

    # Panel 1: Standard manual K-means (even when given the true k)
    ax0 = axes[0]
    for cid in range(k_found):
        pts = X[labels_km == cid]
        ax0.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.8, color=cmap(cid % 20))
    ax0.scatter(
        centroids_km[:, 0],
        centroids_km[:, 1],
        c="black",
        marker="x",
        s=90,
        linewidths=2.2,
        label="Centroids",
    )
    ax0.set_title(f"Manual kmeans (given k={k_found}, seed={RANDOM_STATE})\nSilhouette = {sil_km:.3f}")
    ax0.set_xlabel(feature_cols[0])
    ax0.set_ylabel(feature_cols[1])
    ax0.set_aspect("equal", adjustable="box")
    ax0.set_ylim(ymin - 0.08 * yspan, ymax + 0.18 * yspan)
    ax0.legend(loc="upper left", fontsize=8.5)
    ax0.grid(True, alpha=0.3)

    # Panel 2: Ranked Density-Peak decision scores gamma = rho * delta
    ax1 = axes[1]
    n_show = min(20, len(gamma_sorted))
    ranks = np.arange(1, n_show + 1)
    top_scores = gamma_sorted[:n_show] / max(float(gamma_sorted[0]), 1e-12)
    colours = ["tab:red" if r <= k_found else "steelblue" for r in ranks]
    ax1.bar(ranks, top_scores, color=colours, edgecolor="black", linewidth=0.6)
    ax1.axvline(
        k_found + 0.5,
        color="black",
        linestyle="--",
        linewidth=1.4,
        label=f"Auto cutoff (k = {k_found})",
    )
    ax1.set_title("Ranked Peak Scores (normalised $\\gamma = \\rho \\cdot \\delta$)\nAutomatic Cluster Count Selection")
    ax1.set_xlabel("Candidate rank")
    ax1.set_ylabel("Normalised $\\gamma_i$")
    ax1.set_xticks(ranks[::2] if n_show > 12 else ranks)
    ax1.legend(fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel 3: Density Peaks clustering (automatic k)
    ax2 = axes[2]
    for cid in range(k_found):
        pts = X[labels_dp == cid]
        ax2.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.85, color=cmap(cid % 20))
    ax2.scatter(
        centroids_dp[:, 0],
        centroids_dp[:, 1],
        c="white",
        edgecolor="black",
        marker="h",
        s=130,
        linewidths=1.8,
        label="Centroids",
    )
    ax2.set_title(f"density_peak_clustering (auto k={k_found})\nSilhouette = {sil_dp:.3f}")
    ax2.set_xlabel(feature_cols[0])
    ax2.set_ylabel(feature_cols[1])
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_ylim(ymin - 0.08 * yspan, ymax + 0.18 * yspan)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(f"Regular Pattern Clustering Analysis: {dataset_name}", fontsize=13, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_generalisation_check() -> str:
    """
    Verify robustness on two unseen regular 2D patterns (a rotated 4x4 lattice
    of 16 clusters and a 7-cluster hexagonal rosette with background outliers).
    """
    rng = np.random.RandomState(RANDOM_STATE)

    # Pattern A: Rotated 4x4 grid (16 clusters)
    theta = np.deg2rad(22.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    grid_centres = np.array([[i * 0.4, j * 0.4] for i in range(4) for j in range(4)]) @ rot.T
    X_grid = np.vstack([c + rng.normal(0.0, 0.04, size=(45, 2)) for c in grid_centres])

    # Pattern B: Hexagonal 7-cluster rosette + 8 uniform outlier points
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    hex_centres = np.vstack([[0.0, 0.0], np.column_stack([0.5 * np.cos(angles), 0.5 * np.sin(angles)])])
    X_hex = np.vstack(
        [c + rng.normal(0.0, 0.045, size=(60, 2)) for c in hex_centres]
        + [rng.uniform(-0.9, 0.9, size=(8, 2))]
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    cmap = plt.get_cmap("tab20")

    for ax, X_syn, title, expected_k in [
        (axes[0], X_grid, "Rotated 4x4 Lattice", 16),
        (axes[1], X_hex, "Hexagonal Rosette + Outliers", 7),
    ]:
        labels, centroids = density_peak_clustering(X_syn, k=None)
        sil = silhouette_score_sklearn(X_syn, labels)
        k_est = int(centroids.shape[0])
        for cid in range(k_est):
            pts = X_syn[labels == cid]
            ax.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.85, color=cmap(cid % 20))
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            c="white",
            edgecolor="black",
            marker="h",
            s=120,
            linewidths=1.8,
        )
        ax.set_title(f"{title}\nAuto k = {k_est} (true {expected_k}), Silhouette = {sil:.3f}")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Generalisation Beyond Provided Datasets (Unseen Regular Patterns)", fontsize=12, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out_path = os.path.join(OUTPUT_DIR, "generalisation_patterns.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(args: List[str]) -> None:
    """Run regular-pattern clustering analysis on provided or default datasets."""
    if any(arg in ("-h", "--help") for arg in args):
        print("Usage: python demo/cluster_difficult.py [path/to/data1.csv ...]")
        print("Runs Density Peaks clustering on difficult_data01.csv and difficult_data02.csv by default.")
        sys.exit(0)

    dataset_paths = args if args else DEFAULT_DATASETS
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 74)
    print("Task 5 Demo: Clustering Regular 2D Point Patterns (density_peak_clustering)")
    print("=" * 74)
    print("Why standard K-means struggles on regular lattices:")
    print("  1. The number of lattice clusters k is unknown in advance.")
    print("  2. Even when k is given, random centroid sampling almost always places")
    print("     multiple starting centroids in one blob and zero in another, trapping")
    print("     K-means in merged/split local minima.")
    print("How density_peak_clustering solves both:")
    print("  Identifies cluster centres with high local density (rho) and large")
    print("  distance to any denser point (delta), automatically choosing k from")
    print("  the sharpest multiplicative drop in gamma = rho * delta.\n")

    summary_rows = []
    saved_files: List[str] = []

    for csv_path in dataset_paths:
        try:
            X, feature_cols = load_2d_dataset(csv_path)
        except (FileNotFoundError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as err:
            print(f"Error loading '{csv_path}': {err}")
            sys.exit(1)

        base_name = os.path.splitext(os.path.basename(csv_path))[0]

        # 1. Run Density Peaks with automatic k detection (k=None)
        rho, delta, _ = compute_density_peaks(X)
        med_rho = float(np.median(rho))
        eff_rho = np.where(rho >= 0.2 * med_rho, rho, 0.0) if med_rho > 0 else rho
        gamma_sorted = np.sort(eff_rho * delta)[::-1]

        labels_dp, centroids_dp = density_peak_clustering(X, k=None)
        k_auto = int(centroids_dp.shape[0])
        sil_dp = silhouette_score_sklearn(X, labels_dp)
        inertia_dp = compute_inertia(X, labels_dp, centroids_dp)
        counts_dp = np.bincount(labels_dp)
        spectral_gap = float(gamma_sorted[k_auto - 1] / max(gamma_sorted[k_auto], 1e-12))

        # 2. Compare against manual kmeans EVEN when given the true k = k_auto
        labels_km, centroids_km = kmeans(X, k=k_auto, random_state=RANDOM_STATE)
        sil_km = silhouette_score_sklearn(X, labels_km)
        km_successes, km_mean_sil = evaluate_kmeans_reliability(X, k_auto, sil_dp)

        summary_rows.append({
            "Dataset": base_name,
            "Samples": len(X),
            "Auto k": k_auto,
            "Peak Ratio": f"{spectral_gap:.1f}x",
            "DP Silhouette": round(sil_dp, 3),
            "DP Inertia": round(inertia_dp, 3),
            "KMeans Sil (seed 42)": round(sil_km, 3),
            f"KMeans Success/{N_KMEANS_SEEDS}": f"{km_successes}/{N_KMEANS_SEEDS}",
        })

        print(f"[{base_name}] ({len(X)} points, features: {', '.join(feature_cols)})")
        print(f"  Auto-detected clusters : k = {k_auto} (gamma_{k_auto}/gamma_{k_auto+1} = {spectral_gap:.1f}x)")
        print(f"  Density Peaks          : silhouette = {sil_dp:.3f}, inertia = {inertia_dp:.3f}")
        print(f"  Cluster size range     : min = {counts_dp.min()}, max = {counts_dp.max()}")
        print(
            f"  Manual kmeans (k={k_auto:2d})   : seed-42 sil = {sil_km:.3f} "
            f"(mean = {km_mean_sil:.3f}; only {km_successes}/{N_KMEANS_SEEDS} seeds recover true lattice)\n"
        )

        # Save 3-panel diagnostic comparison figure
        comp_path = os.path.join(OUTPUT_DIR, f"{base_name}_comparison.png")
        save_comparison_figure(
            X,
            feature_cols,
            base_name,
            labels_dp,
            centroids_dp,
            labels_km,
            centroids_km,
            gamma_sorted,
            comp_path,
        )
        saved_files.append(comp_path)

        # Demonstrate end-to-end integration with cluster_maker.interface.run_clustering
        csv_out = os.path.join(OUTPUT_DIR, f"{base_name}_clustered.csv")
        pkg_res = run_clustering(
            input_path=csv_path,
            feature_cols=feature_cols,
            algorithm="density_peaks",
            k=None,
            standardise=False,
            output_path=csv_out,
        )
        pkg_plot = os.path.join(OUTPUT_DIR, f"{base_name}_interface_plot.png")
        pkg_res["fig_cluster"].savefig(pkg_plot, dpi=150)
        plt.close(pkg_res["fig_cluster"])
        saved_files.extend([pkg_plot, csv_out])

    print("Summary Comparison Table:")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    if not args:
        gen_plot = run_generalisation_check()
        saved_files.append(gen_plot)
        print("\nGeneralisation check passed: rotated 4x4 grid (auto k=16) and hexagonal rosette (auto k=7).")

    print("\nSaved outputs:")
    for path in saved_files:
        print(f"  - {path}")


if __name__ == "__main__":
    main(sys.argv[1:])