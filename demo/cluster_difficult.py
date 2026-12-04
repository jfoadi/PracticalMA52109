###
## cluster_maker: clustering regular patterns of points (Task 5)
## Evgenii Kondratenko - University of Bath
## December 2026
###
"""
Cluster data made of blobs placed on a regular pattern, where plain K-means
struggles, and show that the two new algorithms in cluster_maker succeed.

For each dataset the script compares three methods:
  - kmeans: the package K-means with one random start, given the correct k;
  - auto_kmeans: k-means++ starts with restarts, k chosen by silhouette score;
  - affinity_propagation: exemplar-based, the number of clusters emerges itself.
Agreement between clusterings is measured with the adjusted Rand index (ARI):
1 means the same partition, about 0 means unrelated partitions.

Usage (from the project root):
    python demo/cluster_difficult.py [data.csv ...]
With no arguments, data/difficult_data01.csv and data/difficult_data02.csv are used.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures to file without opening windows
import matplotlib.pyplot as plt

from cluster_maker import (adjusted_rand_index, affinity_propagation, auto_kmeans,
                           kmeans, plot_cluster_comparison, plot_silhouette_by_k,
                           robust_kmeans, select_k_silhouette)

DEFAULT_INPUTS = [os.path.join("data", "difficult_data01.csv"),
                  os.path.join("data", "difficult_data02.csv")]
OUTPUT_DIR = os.path.join("demo_output", "cluster_difficult")
SHOWN_DIR = OUTPUT_DIR.replace(os.sep, "/")
RANDOM_STATE = 0
N_BASELINE_SEEDS = 20
N_STABILITY_SEEDS = 5
SAME_PARTITION = 0.99  # ARI above which two clusterings count as the same


# ---------------------------------------------------------------- helpers
def print_header(title: str) -> None:
    """Print a section header so the console output is easy to follow."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def save_figure(fig: plt.Figure, path: str, saved: List[str]) -> None:
    """Save a figure, close it so no window is left open, and record its path."""
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path.replace(os.sep, "/"))


def load_points(path: str) -> np.ndarray:
    """Load the first two numeric columns of a CSV file, exiting with a clear message on failure."""
    if not os.path.exists(path):
        print(f"Error: input file not found: {path}")
        print("Usage: python demo/cluster_difficult.py [data.csv ...]")
        sys.exit(1)
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as err:
        print(f"Error: could not read {path} as CSV ({err}).")
        sys.exit(1)
    numeric = df.select_dtypes(include="number").dropna()
    if numeric.shape[1] < 2 or len(numeric) < 3:
        print(f"Error: {path} needs at least two numeric columns and three rows.")
        sys.exit(1)
    return numeric.iloc[:, :2].to_numpy(dtype=float)


# ---------------------------------------------------------------- computation
def analyse(X: np.ndarray) -> Dict:
    """Run the three methods on X and collect every number the report needs.

    Returns a dict with the silhouette scores by k, the chosen k, the labels of
    each method, timings, the stability of auto_kmeans across seeds and the
    success rate of the single-start baseline.
    """
    start = time.perf_counter()
    scores = select_k_silhouette(X, random_state=RANDOM_STATE)
    best_k = max(scores, key=lambda k: (scores[k], -k))
    labels_auto, _ = robust_kmeans(X, best_k, random_state=RANDOM_STATE)  # = auto_kmeans result
    time_auto = time.perf_counter() - start

    start = time.perf_counter()
    labels_ap, centroids_ap = affinity_propagation(X)
    time_ap = time.perf_counter() - start

    stability = []
    for seed in range(1, N_STABILITY_SEEDS + 1):
        labels, centroids = auto_kmeans(X, random_state=seed)
        stability.append((len(centroids), adjusted_rand_index(labels_auto, labels)))

    baseline = []
    for seed in range(N_BASELINE_SEEDS):
        labels, _ = kmeans(X, best_k, random_state=seed)
        baseline.append((adjusted_rand_index(labels_auto, labels), labels))
    worst_ari, worst_labels = min(baseline, key=lambda item: item[0])

    return {
        "scores": scores, "best_k": best_k,
        "labels_auto": labels_auto, "time_auto": time_auto,
        "labels_ap": labels_ap, "k_ap": len(centroids_ap), "time_ap": time_ap,
        "agreement": adjusted_rand_index(labels_auto, labels_ap),
        "stability": stability,
        "baseline_ari": np.array([ari for ari, _ in baseline]),
        "worst_ari": worst_ari, "worst_labels": worst_labels,
    }


# ---------------------------------------------------------------- reporting
def report(name: str, X: np.ndarray, res: Dict, step: int) -> None:
    """Print the results for one dataset as numbered steps with rounded tables."""
    k = res["best_k"]
    print_header(f"Dataset {name}: {len(X)} points")
    print(f"x from {X[:, 0].min():.2f} to {X[:, 0].max():.2f}, "
          f"y from {X[:, 1].min():.2f} to {X[:, 1].max():.2f}")

    print(f"\nStep {step}.1  auto_kmeans: silhouette score for k = "
          f"{min(res['scores'])} to {max(res['scores'])} (top 5 shown)")
    top = sorted(res["scores"].items(), key=lambda item: -item[1])[:5]
    print(pd.DataFrame(top, columns=["k", "silhouette"]).round(3).to_string(index=False))
    sizes = np.bincount(res["labels_auto"])
    print(f"Chosen k = {k} (silhouette {res['scores'][k]:.3f}); cluster sizes "
          f"{sizes.min()} to {sizes.max()}; {res['time_auto']:.1f} s")

    sizes_ap = np.bincount(res["labels_ap"])
    print(f"\nStep {step}.2  affinity_propagation (no k given)")
    print(f"Found k = {res['k_ap']}; cluster sizes {sizes_ap.min()} to {sizes_ap.max()}; "
          f"{res['time_ap']:.1f} s")
    print(f"Agreement with auto_kmeans: ARI = {res['agreement']:.3f}")

    ks = [k_found for k_found, _ in res["stability"]]
    aris = [ari for _, ari in res["stability"]]
    print(f"\nStep {step}.3  stability of auto_kmeans over {N_STABILITY_SEEDS} more seeds")
    print(f"k found: {sorted(set(ks))}; ARI with the first run: {min(aris):.3f} to {max(aris):.3f}")

    base = res["baseline_ari"]
    n_ok = int(np.sum(base >= SAME_PARTITION))
    worst_sizes = np.bincount(res["worst_labels"], minlength=k)
    print(f"\nStep {step}.4  baseline: package kmeans (one random start) told k = {k}")
    print(pd.DataFrame([{
        "seeds": N_BASELINE_SEEDS, "correct": n_ok, "mean ARI": base.mean(),
        "worst ARI": base.min(), "worst run sizes": f"{worst_sizes.min()}-{worst_sizes.max()}",
    }]).round(3).to_string(index=False))


def make_figures(stem: str, X: np.ndarray, res: Dict, saved: List[str]) -> None:
    """Save the silhouette chart and the method comparison for one dataset."""
    k = res["best_k"]
    fig, _ = plot_silhouette_by_k(
        res["scores"], best_k=k,
        title=f"{stem}: silhouette is highest at k = {k} ({res['scores'][k]:.3f})")
    save_figure(fig, os.path.join(OUTPUT_DIR, f"{stem}_01_silhouette_by_k.png"), saved)

    panels = {
        "Raw data": None,
        f"kmeans, worst of {N_BASELINE_SEEDS} seeds\n(ARI {res['worst_ari']:.2f})": res["worst_labels"],
        f"auto_kmeans\n(k = {k} chosen by silhouette)": res["labels_auto"],
        f"affinity_propagation\n(k = {res['k_ap']} found, ARI {res['agreement']:.2f})": res["labels_ap"],
    }
    fig, _ = plot_cluster_comparison(
        X, panels, title=f"{stem}: both new methods find the {k} blobs; single-start kmeans can fail")
    save_figure(fig, os.path.join(OUTPUT_DIR, f"{stem}_02_method_comparison.png"), saved)


def main(args: List[str]) -> None:
    """Analyse each dataset, print the findings and save two figures per dataset.

    Figures produced (per dataset):
      <name>_01_silhouette_by_k.png    silhouette score for each k, chosen k highlighted
      <name>_02_method_comparison.png  raw data, worst baseline run, auto_kmeans, affinity_propagation
    """
    paths = args if args else DEFAULT_INPUTS
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved: List[str] = []
    summary = []

    print_header("Clustering regular patterns of points with cluster_maker")
    print(f"Input files : {', '.join(p.replace(os.sep, '/') for p in paths)}")
    print(f"Outputs     : {SHOWN_DIR}/")
    print("Each dataset takes a few seconds (several K-means runs per k).")

    for step, path in enumerate(paths, start=1):
        X = load_points(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        res = analyse(X)
        report(stem, X, res, step)
        make_figures(stem, X, res, saved)
        summary.append({
            "dataset": stem, "points": len(X), "k auto_kmeans": res["best_k"],
            "k affinity": res["k_ap"], "ARI auto vs affinity": res["agreement"],
            "auto_kmeans stable": "yes" if all(ari >= SAME_PARTITION for _, ari in res["stability"]) else "NO",
            "kmeans correct runs": f"{int(np.sum(res['baseline_ari'] >= SAME_PARTITION))}/{N_BASELINE_SEEDS}",
        })

    print_header("Summary")
    table = pd.DataFrame(summary)
    print(table.round(3).to_string(index=False))

    print_header("Conclusion")
    for row in summary:
        print(f"{row['dataset']}: {row['k auto_kmeans']} clusters, because:")
        print(f"  - auto_kmeans chooses k = {row['k auto_kmeans']} by silhouette and "
              f"affinity_propagation independently finds k = {row['k affinity']};")
        print(f"  - the two partitions agree (ARI = {row['ARI auto vs affinity']:.3f});")
        print(f"  - auto_kmeans gives the same answer for every seed tried: {row['auto_kmeans stable']};")
        print(f"  - plain kmeans, even told the right k, is correct in only "
              f"{row['kmeans correct runs']} random starts.")
    print("\nSaved files:")
    for path in saved:
        print(f"  - {path}")
    print(f"Start with {saved[1]}.")


if __name__ == "__main__":
    main(sys.argv[1:])
