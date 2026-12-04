# Prasidhee Hathi - 04/12/2026
# uses 5 cluster_maker modules: dataframe_builder, preprocessing, algorithms, evaluation, and plotting_clustered
###
## cluster_maker: interactive learning demo for first-year students
## Designed for beginners with no prior knowledge of clustering.
## Run from the project root:
##     python demo/interactive_demo.py
###

from __future__ import annotations

import argparse
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Import clustering algorithms, synthetic data tools, evaluation metrics,
# plotting helpers, and preprocessing functions from cluster_maker.
from cluster_maker.algorithms import kmeans, sklearn_kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.evaluation import compute_inertia, elbow_curve, silhouette_score_sklearn
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow
from cluster_maker.preprocessing import select_features, standardise_features


# --- Input helper functions (keep terminal prompts safe and beginner-friendly) ---

def _prompt_int(message: str, default: int, min_val: int, max_val: int) -> int:
    """Prompt the user for an integer within [min_val, max_val], with safe fallback."""
    while True:
        # Press Enter to accept the default value; otherwise validate a whole number in range.
        raw = input(f"{message} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            value = int(raw)
            if min_val <= value <= max_val:
                return value
            print(f"Please enter a whole number between {min_val} and {max_val}.")
        except ValueError:
            print("That wasn't a whole number—please try again.")


def _prompt_float(message: str, default: float, min_val: float, max_val: float) -> float:
    """Prompt the user for a float within [min_val, max_val], with safe fallback."""
    while True:
        # Accept decimals (floats) within bounds so students can tune noise/spread safely.
        raw = input(f"{message} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            value = float(raw)
            if min_val <= value <= max_val:
                return value
            print(f"Please enter a number between {min_val} and {max_val}.")
        except ValueError:
            print("That wasn't a valid number—please try again.")


def _prompt_yes_no(message: str, default: bool = True) -> bool:
    """Prompt the user with a y/n question."""
    hint = "Y/n" if default else "y/N"
    while True:
        # Normalise input to lowercase so 'Y', 'yes', 'n', or 'no' all work cleanly.
        raw = input(f"{message} ({hint}): ").strip().lower()
        if raw == "":
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("Please type 'y' or 'n'.")


def _prompt_choice(message: str, options: List[str], default_idx: int = 0) -> str:
    """Prompt the user to choose one option by number or name."""
    while True:
        print(message)
        for idx, opt in enumerate(options, start=1):
            marker = " (default)" if idx - 1 == default_idx else ""
            print(f"  {idx}. {opt}{marker}")
        raw = input("Enter choice number: ").strip()
        if raw == "":
            return options[default_idx]
        # Allow selecting either by 1-based menu number or by typing the option name.
        if raw.isdigit():
            pos = int(raw) - 1
            if 0 <= pos < len(options):
                return options[pos]
        for opt in options:
            if raw.lower() == opt.lower():
                return opt
        print("Invalid selection—please pick one of the listed options.")


# --- Dataset creation and result interpretation ---

def build_student_dataset(
    preset: str,
    cluster_std: float,
    n_points: int,
    random_state: int,
) -> pd.DataFrame:
    """
    Create synthetic 2D data using cluster_maker.dataframe_builder so students can
    see how cluster spread and feature scale affect grouping.
    """
    if preset == "well_separated":
        # Three clear groups in a 2D feature space
        specs = [
            {"name": "study_hours", "reps": [2.0, 8.0, 5.0]},
            {"name": "quiz_score", "reps": [35.0, 85.0, 60.0]},
        ]
    elif preset == "overlapping":
        # Groups closer together so cluster boundaries are less obvious
        specs = [
            {"name": "study_hours", "reps": [4.0, 6.2, 5.1]},
            {"name": "quiz_score", "reps": [55.0, 68.0, 61.5]},
        ]
    else:
        # Different scales across axes: small horizontal spread, wide vertical spread
        specs = [
            {"name": "feature_a", "reps": [0.0, 1.5, -1.5]},
            {"name": "feature_b", "reps": [-40.0, 40.0, 0.0]},
        ]

    # Build the cluster-centre template DataFrame, then sample noisy points around each centre.
    seed_df = define_dataframe_structure(specs)
    return simulate_data(
        seed_df=seed_df,
        n_points=n_points,
        cluster_std=cluster_std,
        random_state=random_state,
    )


def interpret_results(k: int, standardise: bool, inertia: float, silhouette: float | None) -> None:
    """Print beginner-friendly takeaways explaining what the numbers mean."""
    print("\n--- What Do These Results Mean? ---")
    print(f"- You asked K-means to group the data into k = {k} clusters.")
    # Inertia measures compactness within clusters (smaller = tighter clusters).
    print(
        "- Inertia (within-cluster sum of squared distances): lower means points sit "
        f"closer to their cluster centre. Current inertia = {inertia:.2f}."
    )
    # Silhouette score is undefined when k < 2 because there are no separate clusters to compare.
    if silhouette is not None:
        print(
            "- Silhouette score (ranges from -1 to +1; higher generally means "
            f"cleaner separation between clusters): current score = {silhouette:.3f}."
        )
    # Explain how scaling changes distances between data points.
    if standardise:
        print(
            "- Standardisation was ON: each feature was rescaled to mean 0 and "
            "standard deviation 1 so large-scale features don't overpower small-scale ones."
        )
    else:
        print(
            "- Standardisation was OFF: raw feature units were used directly, which "
            "can let features with larger numbers dominate distance calculations."
        )


# --- Core clustering and plotting pipeline ---

def run_step_by_step_demo(
    preset: str = "different_scales",
    cluster_std: float = 1.2,
    n_points: int = 180,
    standardise: bool = True,
    k: int = 3,
    algorithm: str = "kmeans",
    show_elbow: bool = True,
    random_state: int = 42,
) -> Tuple[plt.Figure, plt.Figure | None]:
    """Execute the full educational clustering workflow and return figures."""
    # Generate synthetic data (excluding 'true_cluster' so K-means learns without ground-truth labels).
    df = build_student_dataset(
        preset=preset,
        cluster_std=cluster_std,
        n_points=n_points,
        random_state=random_state,
    )
    feature_cols = [col for col in df.columns if col != "true_cluster"]

    # 1. Select numeric features and optionally standardise
    X_df = select_features(df, feature_cols)
    X_raw = X_df.to_numpy(dtype=float)
    # Keep a copy when standardise=False so the unscaled array isn't accidentally mutated.
    X_work = standardise_features(X_raw) if standardise else X_raw.copy()

    # 2. Run chosen K-means implementation (returns cluster label per point + cluster centres)
    if algorithm == "sklearn_kmeans":
        labels, centroids = sklearn_kmeans(X_work, k=k, random_state=random_state)
    else:
        labels, centroids = kmeans(X_work, k=k, random_state=random_state)

    # 3. Evaluate clustering quality
    inertia = compute_inertia(X_work, labels, centroids)
    silhouette = silhouette_score_sklearn(X_work, labels) if k >= 2 else None
    interpret_results(k=k, standardise=standardise, inertia=inertia, silhouette=silhouette)

    # 4. Visualise 2D clusters and centroids
    scale_note = "Standardised" if standardise else "Raw Scale"
    fig_cluster, ax_cluster = plot_clusters_2d(
        X_work,
        labels,
        centroids=centroids,
        title=f"K-Means ({algorithm}, k={k}) — {scale_note}",
    )
    # Label axes clearly so students see which features and scales are plotted.
    ax_cluster.set_xlabel(f"{feature_cols[0]} ({scale_note})")
    ax_cluster.set_ylabel(f"{feature_cols[1]} ({scale_note})")
    fig_cluster.tight_layout()

    # 5. Optional elbow curve across k = 1..6 to compare different numbers of clusters
    fig_elbow = None
    if show_elbow:
        k_values = [1, 2, 3, 4, 5, 6]
        inertias = elbow_curve(
            X_work,
            k_values=k_values,
            random_state=random_state,
            use_sklearn=(algorithm == "sklearn_kmeans"),
        )
        fig_elbow, _ = plot_elbow(
            k_values,
            [inertias[val] for val in k_values],
            title=f"Elbow Curve ({scale_note})",
        )

    return fig_cluster, fig_elbow


# --- Interactive loop and command-line entry point ---

def interactive_session(random_state: int = 42) -> None:
    """Guide a beginner step-by-step through creating data, clustering, and inspecting plots."""
    print("Welcome to the cluster_maker Interactive Beginner Demo!")
    print("Clustering groups similar data points together without using")
    print("pre-labelled answers. Try changing settings to see what happens!")


    # Loop so students can run multiple experiments and compare results side by side.
    while True:
        preset = _prompt_choice(
            "\nStep 1 — Choose a synthetic dataset scenario:",
            ["well_separated", "overlapping", "different_scales"],
            default_idx=2,
        )
        cluster_std = _prompt_float(
            "Step 2 — How noisy/spread out should each cluster be? (0.2 = tight, 3.0 = messy)",
            default=1.2,
            min_val=0.1,
            max_val=5.0,
        )
        n_points = _prompt_int(
            "Step 3 — How many total data points should we generate?",
            default=180,
            min_val=15,
            max_val=1000,
        )
        standardise = _prompt_yes_no(
            "Step 4 — Standardise features before clustering?",
            default=True,
        )
        k = _prompt_int(
            "Step 5 — How many clusters (k) should K-means look for?",
            default=3,
            min_val=1,
            max_val=8,
        )
        algorithm = _prompt_choice(
            "Step 6 — Which K-means implementation would you like to run?",
            ["kmeans", "sklearn_kmeans"],
            default_idx=0,
        )
        show_elbow = _prompt_yes_no(
            "Step 7 — Also plot an elbow curve for k = 1..6 to compare cluster counts?",
            default=True,
        )

        run_step_by_step_demo(
            preset=preset,
            cluster_std=cluster_std,
            n_points=n_points,
            standardise=standardise,
            k=k,
            algorithm=algorithm,
            show_elbow=show_elbow,
            random_state=random_state,
        )
        # Display generated figures and wait until the plot windows are closed.
        plt.show()

        if not _prompt_yes_no("\nWould you like to try another experiment?", default=False):
            print("Thanks for exploring clustering with cluster_maker!")
            break


def main() -> None:
    # Parse optional CLI flags so the script supports both guided prompts and single non-interactive runs.
    parser = argparse.ArgumentParser(
        description="Interactive beginner demonstration of the cluster_maker package."
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run a single preset experiment without waiting for terminal input.",
    )
    parser.add_argument(
        "--preset",
        choices=["well_separated", "overlapping", "different_scales"],
        default="different_scales",
    )
    parser.add_argument("--cluster-std", type=float, default=1.2)
    parser.add_argument("--n-points", type=int, default=180)
    parser.add_argument("--no-standardise", action="store_true")
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument(
        "--algorithm",
        choices=["kmeans", "sklearn_kmeans"],
        default="kmeans",
    )
    parser.add_argument("--no-elbow", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.non_interactive:
        run_step_by_step_demo(
            preset=args.preset,
            cluster_std=args.cluster_std,
            n_points=args.n_points,
            standardise=not args.no_standardise,
            k=args.k,
            algorithm=args.algorithm,
            show_elbow=not args.no_elbow,
            random_state=args.seed,
        )
        plt.show()
    else:
        interactive_session(random_state=args.seed)


if __name__ == "__main__":
    # Only run when executed directly as a script, not when imported elsewhere.
    main()