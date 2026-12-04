"""
cluster_maker

An educational Python package for generating synthetic clustered data,
running clustering algorithms, evaluating results, and producing
user-friendly plots. Designed for practicals and exams where students
work with an incomplete or faulty version of the package and must fix it.

Allowed libraries:
- Python standard library
- numpy
- pandas
- matplotlib
- scipy
- scikit-learn
"""

# --- Data generation & basic analysis ---
from .dataframe_builder import define_dataframe_structure, simulate_data, distort_clusters
from .data_analyser import calculate_descriptive_statistics, calculate_correlation
from .data_exporter import export_to_csv, export_formatted

# --- Preprocessing ---
from .preprocessing import select_features, standardise_features

# --- Clustering algorithms ---
from .algorithms import (
    kmeans,
    sklearn_kmeans,
    init_centroids,
    assign_clusters,
    update_centroids,
    init_centroids_plusplus,
    robust_kmeans,
    select_k_silhouette,
    auto_kmeans,
    affinity_propagation,
    destretch_clustering,
)

# --- Evaluation ---
from .evaluation import (
    compute_inertia,
    silhouette_score_sklearn,
    elbow_curve,
    adjusted_rand_index,
)

# --- Plotting ---
from .plotting_clustered import (
    plot_clusters_2d,
    plot_elbow,
    plot_silhouette_by_k,
    plot_cluster_comparison,
    cluster_colour,
    save_figure,
    plot_stretch_view,
    plot_methods_grid,
    plot_ari_by_method,
)

# --- High-level interface ---
from .interface import run_clustering


__all__ = [
    # Data generation
    "define_dataframe_structure",
    "simulate_data",
    "distort_clusters",

    # Analysis
    "calculate_descriptive_statistics",
    "calculate_correlation",

    # Export
    "export_to_csv",
    "export_formatted",

    # Preprocessing
    "select_features",
    "standardise_features",

    # Algorithms
    "kmeans",
    "sklearn_kmeans",
    "init_centroids",
    "assign_clusters",
    "update_centroids",
    "init_centroids_plusplus",
    "robust_kmeans",
    "select_k_silhouette",
    "auto_kmeans",
    "affinity_propagation",
    "destretch_clustering",

    # Evaluation
    "compute_inertia",
    "silhouette_score_sklearn",
    "elbow_curve",
    "adjusted_rand_index",

    # Plotting
    "plot_clusters_2d",
    "plot_elbow",
    "plot_silhouette_by_k",
    "plot_cluster_comparison",
    "cluster_colour",
    "save_figure",
    "plot_stretch_view",
    "plot_methods_grid",
    "plot_ari_by_method",

    # High-level orchestration
    "run_clustering",
]