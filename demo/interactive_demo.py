###
## Pavlo SHkuropatslkyi - University of Bath
## November 2026
## cluster_maker: interactive learning demo for first-year undergraduates
## Explores data generation, preprocessing, K-means, evaluation, and plotting.
###

"""
Interactive clustering tutorial for the cluster_maker package.

No prior background in clustering is required. Students can explore how K-means works,
how the number of clusters (k) affects results, and how feature standardisation
changes the outcome. Students can also choose or generate a dataset, vary clustering
parameters, compare results across runs, and inspect saved plots without halting execution.

Usage (from the project root):
    python demo/interactive_demo.py
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # Save plots to disk without blocking the terminal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import kmeans, sklearn_kmeans
from cluster_maker.data_analyser import calculate_descriptive_statistics
from cluster_maker.data_exporter import export_to_csv
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.evaluation import (
    compute_inertia,
    elbow_curve,
    silhouette_score_sklearn,
)
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow
from cluster_maker.preprocessing import select_features, standardise_features

DEFAULT_CSV = os.path.join("data", "demo_data.csv")
OUTPUT_DIR = os.path.join("demo_output", "interactive_demo")
RANDOM_STATE = 42


# Safe user-input helpers (prevent crashes on typos, out-of-range values, EOF)

def print_banner(title: str) -> None:
    """Print a clear section divider to keep terminal output easy to scan."""
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def prompt_choice(prompt: str, valid_options: Dict[str, str]) -> str:
    """
    Ask the user to pick one option from `valid_options`.
    Repeats with a helpful hint until a valid choice is entered.
    """
    for key, description in valid_options.items():
        print(f"  [{key}] {description}")
    valid_keys = {k.lower(): k for k in valid_options}

    while True:
        raw = input(f"{prompt} ({'/'.join(valid_options.keys())}): ").strip().lower()
        if raw in valid_keys:
            return valid_keys[raw]
        print(f"  Invalid choice '{raw}'. Please enter one of: {', '.join(valid_options.keys())}.")


def prompt_int(prompt: str, min_val: int, max_val: int, default: int) -> int:
    """
    Ask the user for an integer within [min_val, max_val].
    Pressing Enter selects `default`.
    """
    while True:
        raw = input(f"{prompt} [{min_val}-{max_val}, default {default}]: ").strip()
        if raw == "":
            return default
        try:
            value = int(raw)
        except ValueError:
            print(f"  Please enter a whole number between {min_val} and {max_val}.")
            continue
        if min_val <= value <= max_val:
            return value
        print(f"  Out of range: enter a number from {min_val} to {max_val}.")


def prompt_float(prompt: str, min_val: float, max_val: float, default: float) -> float:
    """
    Ask the user for a floating-point number within [min_val, max_val].
    Pressing Enter selects `default`.
    """
    while True:
        raw = input(f"{prompt} [{min_val}-{max_val}, default {default}]: ").strip()
        if raw == "":
            return default
        try:
            value = float(raw)
        except ValueError:
            print(f"  Please enter a number between {min_val} and {max_val}.")
            continue
        if min_val <= value <= max_val:
            return value
        print(f"  Out of range: enter a number from {min_val} to {max_val}.")


def prompt_yes_no(prompt: str, default: bool = True) -> bool:
    """Ask a yes/no question; pressing Enter selects `default`."""
    hint = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{prompt} [{hint}]: ").strip().lower()
        if raw == "":
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("  Please enter 'y' for yes or 'n' for no.")


# Dataset loading and synthetic data generation

def load_or_create_dataset() -> Tuple[pd.DataFrame, List[str], str]:
    """
    Let the student either generate a synthetic 2D dataset or load a CSV file.
    Returns (df, feature_cols, dataset_label).
    """
    print_banner("Step 1: Choose a dataset")
    print("You can either generate a synthetic 2D dataset (where you control how")
    print("spread out the groups are) or load an existing CSV file.\n")

    choice = prompt_choice(
        "Select dataset source",
        {
            "1": "Generate a synthetic 2D dataset (3 true clusters, different feature scales)",
            "2": f"Load built-in demo dataset ({DEFAULT_CSV})",
            "3": "Load a custom CSV file from disk",
        },
    )

    if choice == "1":
        print("\nSynthetic data uses two features on different scales (x in 0..100, y in 0..10)")
        print("so you can see why standardising features matters in clustering.")
        n_points = prompt_int("Total number of points to generate", 30, 600, default=180)
        spread = prompt_float(
            "Cluster spread (smaller = tighter groups, larger = overlapping)",
            0.3,
            5.0,
            default=1.2,
        )
        # Define 3 centres with deliberately different x and y scales
        specs = [
            {"name": "feature_x", "reps": [10.0, 50.0, 90.0]},
            {"name": "feature_y", "reps": [2.0, 8.0, 3.0]},
        ]
        seed_df = define_dataframe_structure(specs)
        df = simulate_data(
            seed_df,
            n_points=n_points,
            cluster_std=spread,
            random_state=RANDOM_STATE,
        )
        feature_cols = ["feature_x", "feature_y"]
        label = f"synthetic_n{n_points}_std{spread:.1f}"
        return df, feature_cols, label

    # Option 2 or 3: load from CSV with graceful retry on invalid paths
    while True:
        csv_path = DEFAULT_CSV if choice == "2" else input("Enter path to CSV file: ").strip()
        if not os.path.isfile(csv_path):
            print(f"  File not found: '{csv_path}'. Please try again.")
            choice = "3"
            continue
        try:
            df = pd.read_csv(csv_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as err:
            print(f"  Could not read CSV ({err}). Please try another file.")
            choice = "3"
            continue

        numeric_cols = [
            col for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col]) and col.lower() != "true_cluster"
        ]
        if len(numeric_cols) < 2:
            print("  This CSV needs at least two numeric columns for 2D clustering.")
            choice = "3"
            continue

        feature_cols = numeric_cols[:2]
        X_check = select_features(df, feature_cols).to_numpy(dtype=float)
        if not np.all(np.isfinite(X_check)):
            print("  This CSV contains missing (NaN) or infinite values in the first two columns.")
            choice = "3"
            continue

        label = os.path.splitext(os.path.basename(csv_path))[0]
        return df, feature_cols, label


# Clustering experiment runner

def run_experiment(
    df: pd.DataFrame,
    feature_cols: List[str],
    dataset_label: str,
    run_number: int,
) -> Dict[str, Any]:
    """Guide the student through one clustering run and save its visualisations."""
    print_banner(f"Step 2: Configure Experiment #{run_number}")

    max_k = min(10, len(df) - 1)
    k = prompt_int("How many clusters (k) should K-means look for?", 2, max_k, default=3)

    print("\nStandardisation rescales every feature to mean 0 and std 1 so no")
    print("single large-scale column dominates Euclidean distances.")
    use_std = prompt_yes_no("Standardise features before clustering?", default=True)

    print("\nChoose a K-means implementation:")
    alg_choice = prompt_choice(
        "Algorithm",
        {
            "1": "Manual kmeans (from-scratch implementation in cluster_maker)",
            "2": "sklearn_kmeans (scikit-learn wrapper with 10 random restarts)",
        },
    )
    alg_name = "kmeans" if alg_choice == "1" else "sklearn_kmeans"

    make_elbow = prompt_yes_no(
        "\nAlso plot an Elbow Curve (k = 1 to 8) to see how inertia drops?",
        default=(run_number == 1),
    )

    # Prepare features via cluster_maker.preprocessing
    X = select_features(df, feature_cols).to_numpy(dtype=float)
    X_work = standardise_features(X) if use_std else X.copy()

    # Run clustering via cluster_maker.algorithms
    if alg_name == "kmeans":
        labels, centroids = kmeans(X_work, k=k, random_state=RANDOM_STATE)
    else:
        labels, centroids = sklearn_kmeans(X_work, k=k, random_state=RANDOM_STATE)

    # Evaluate via cluster_maker.evaluation
    inertia = compute_inertia(X_work, labels, centroids)
    try:
        silhouette: Optional[float] = silhouette_score_sklearn(X_work, labels)
    except ValueError:
        silhouette = None

    counts = np.bincount(labels)
    sil_text = f"{silhouette:.3f}" if silhouette is not None else "n/a"

    # Present results in plain language
    print_banner(f"Results for Experiment #{run_number}")
    print(f"  Dataset        : {dataset_label} ({len(df)} points, features: {', '.join(feature_cols)})")
    print(f"  Settings       : algorithm={alg_name}, k={k}, standardise={use_std}")
    print(f"  Cluster sizes  : " + ", ".join(f"cluster {i}: {n}" for i, n in enumerate(counts)))
    print(f"  Inertia        : {inertia:.2f}  (lower = tighter clusters; always drops as k grows)")
    print(f"  Silhouette     : {sil_text}  (from -1 to +1; closer to +1 = better separated)")

    # Save 2D cluster plot via cluster_maker.plotting_clustered
    std_tag = "std_on" if use_std else "std_off"
    plot_name = f"run{run_number}_{dataset_label}_{alg_name}_k{k}_{std_tag}.png"
    plot_path = os.path.join(OUTPUT_DIR, plot_name)
    fig, ax = plot_clusters_2d(
        X_work,
        labels,
        centroids=centroids,
        title=f"Run #{run_number}: {alg_name} (k={k}, standardise={use_std}, silhouette={sil_text})",
    )
    ax.set_xlabel(f"{feature_cols[0]}{' (standardised)' if use_std else ''}")
    ax.set_ylabel(f"{feature_cols[1]}{' (standardised)' if use_std else ''}")
    ax.grid(True, alpha=0.3)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\n  Saved cluster plot : {plot_path}")

    # Optional elbow curve
    if make_elbow:
        k_vals = list(range(1, min(9, len(df))))
        inertias = elbow_curve(
            X_work,
            k_values=k_vals,
            random_state=RANDOM_STATE,
            use_sklearn=(alg_name == "sklearn_kmeans"),
        )
        elbow_path = os.path.join(OUTPUT_DIR, f"run{run_number}_{dataset_label}_elbow_{std_tag}.png")
        fig_e, _ = plot_elbow(
            k_vals,
            [inertias[val] for val in k_vals],
            title=f"Elbow Curve ({dataset_label}, standardise={use_std})",
        )
        fig_e.savefig(elbow_path, dpi=150)
        plt.close(fig_e)
        print(f"  Saved elbow plot   : {elbow_path}")

    # Optional CSV export via cluster_maker.data_exporter
    if prompt_yes_no("Save the labelled dataset to CSV?", default=False):
        out_df = df.copy()
        out_df["cluster"] = labels
        csv_out = os.path.join(OUTPUT_DIR, f"run{run_number}_{dataset_label}_k{k}.csv")
        export_to_csv(out_df, csv_out, delimiter=",", include_index=False)
        print(f"  Saved labelled CSV : {csv_out}")

    return {
        "run": run_number,
        "dataset": dataset_label,
        "algorithm": alg_name,
        "k": k,
        "standardise": use_std,
        "inertia": round(inertia, 2),
        "silhouette": round(silhouette, 3) if silhouette is not None else None,
    }


def main() -> None:
    """Entry point for the interactive clustering demonstration."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print_banner("Welcome to the cluster_maker Interactive Demo")
    print("Clustering automatically groups similar data points when you do not")
    print("have labels in advance. In this demo you will test how your choices")
    print("(number of clusters k, feature standardisation, and algorithm) affect")
    print("the resulting groups. All plots are saved automatically without")
    print(f"popping up blocking windows, inside: {OUTPUT_DIR}/")
    print("\nTip: Press Ctrl+C at any time to exit.")

    history: List[Dict[str, Any]] = []
    run_number = 0

    df, feature_cols, dataset_label = load_or_create_dataset()
    print("\nQuick summary of your chosen features:")
    print(calculate_descriptive_statistics(df[feature_cols]).round(2).to_string())

    while True:
        run_number += 1
        record = run_experiment(df, feature_cols, dataset_label, run_number)
        history.append(record)

        if len(history) > 1:
            print_banner("Comparison of Your Experiments So Far")
            print(pd.DataFrame(history).to_string(index=False))

        print("\nWhat would you like to do next?")
        next_action = prompt_choice(
            "Next step",
            {
                "1": "Run another experiment on the same dataset (change k / standardisation / algorithm)",
                "2": "Switch to a different dataset",
                "q": "Quit demo",
            },
        )
        if next_action == "q":
            break
        if next_action == "2":
            df, feature_cols, dataset_label = load_or_create_dataset()
            print("\nQuick summary of your chosen features:")
            print(calculate_descriptive_statistics(df[feature_cols]).round(2).to_string())

    print_banner("Session Complete")
    if history:
        print(pd.DataFrame(history).to_string(index=False))
    print(f"\nAll plots and exports are saved in: {OUTPUT_DIR}/")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n\nExiting interactive demo. Goodbye!")
        sys.exit(0)