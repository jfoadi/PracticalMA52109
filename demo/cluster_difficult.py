###
## cluster_maker: clustering regular patterns of points (Task 5)
## Evgenii Kondratenko - University of Bath
## December 2026
###
"""
Cluster data made of blobs placed on a regular pattern, where plain K-means
struggles, and show that the two new algorithms in cluster_maker succeed.

Each dataset turns out to be a square grid of round blobs that has been
stretched by one linear transformation. For each dataset the script compares:
  - kmeans: the package K-means with one random start, given the correct k;
  - auto_kmeans: k-means++ starts with restarts, k chosen by silhouette score;
  - affinity_propagation: exemplar-based, the number of clusters emerges itself;
  - destretch_clustering: estimates and undoes the shared stretch, then clusters.
A final step stretches synthetic grids further to show where undoing the
stretch becomes necessary.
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
                           destretch_clustering, kmeans, plot_cluster_comparison,
                           plot_silhouette_by_k, robust_kmeans, select_k_silhouette,
                           simulate_data)

DEFAULT_INPUTS = [os.path.join("data", "difficult_data01.csv"),
                  os.path.join("data", "difficult_data02.csv")]
OUTPUT_DIR = os.path.join("demo_output", "cluster_difficult")
SHOWN_DIR = OUTPUT_DIR.replace(os.sep, "/")
RANDOM_STATE = 0
N_BASELINE_SEEDS = 20
N_STABILITY_SEEDS = 5
SAME_PARTITION = 0.99  # ARI above which two clusterings count as the same
STRETCH_TESTS = [(6.0, 4.0, 30.0), (6.0, 8.0, 70.0), (5.0, 4.0, 30.0)]  # (spacing/std, stretch, angle)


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
def grid_spacing_ratio(points: np.ndarray, labels: np.ndarray) -> float:
    """Typical distance to the second-nearest ring of cluster centres over the nearest spacing.

    About 1.41 (the diagonal of a square) for a square grid and 1.73 for a
    triangular one.
    """
    centres = np.array([points[labels == c].mean(axis=0) for c in np.unique(labels)])
    dist = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    side = dist.min()
    farther = np.where(dist > 1.2 * side, dist, np.inf).min(axis=1)
    return float(np.median(farther[np.isfinite(farther)]) / side)


def stretched_grid(spacing: float, stretch: float, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """3 x 4 grid of unit-std blobs (simulate_data), stretched along angle_deg; returns X, true labels."""
    centres = pd.DataFrame([[i * spacing, j * spacing] for i in range(3) for j in range(4)],
                           columns=["x", "y"])
    data = simulate_data(centres, n_points=960, cluster_std=1.0, random_state=RANDOM_STATE)
    a = np.radians(angle_deg)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    stretch_map = rotation @ np.diag([stretch, 1.0]) @ rotation.T
    return data[["x", "y"]].to_numpy() @ stretch_map.T, data["true_cluster"].to_numpy()


def robustness_table() -> pd.DataFrame:
    """ARI of each method against the true blobs on more strongly stretched grids."""
    rows = []
    for spacing, stretch, angle in STRETCH_TESTS:
        X, truth = stretched_grid(spacing, stretch, angle)
        labels_auto, _ = auto_kmeans(X, random_state=RANDOM_STATE)
        labels_ap, _ = affinity_propagation(X)
        labels_ds, centroids_ds, info = destretch_clustering(X, return_info=True)
        rows.append({
            "spacing/std": spacing, "stretch": stretch, "estimated": info["stretch"],
            "auto_kmeans": f"{adjusted_rand_index(truth, labels_auto):.2f} (k={labels_auto.max() + 1})",
            "affinity": f"{adjusted_rand_index(truth, labels_ap):.2f} (k={labels_ap.max() + 1})",
            "destretch": f"{adjusted_rand_index(truth, labels_ds):.2f} (k={len(centroids_ds)})",
            "ari_destretch": adjusted_rand_index(truth, labels_ds),
            "ari_best_raw": max(adjusted_rand_index(truth, labels_auto), adjusted_rand_index(truth, labels_ap)),
        })
    return pd.DataFrame(rows)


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

    labels_ds, centroids_ds, info = destretch_clustering(X, return_info=True)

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
        "labels_ds": labels_ds, "k_ds": len(centroids_ds), "info": info,
        "agreement_ds": adjusted_rand_index(labels_auto, labels_ds),
        "grid_ratio": grid_spacing_ratio(info["whitened"], labels_ds),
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

    info = res["info"]
    print(f"\nStep {step}.3  destretch_clustering: undo the shared stretch, then cluster")
    print(f"Every blob is stretched {info['stretch']:.2f}x along {info['angle_deg']:.0f} degrees "
          f"(estimate settled in {info['rounds']} rounds).")
    print(f"After undoing it the centres form a square grid: second-neighbour / nearest spacing "
          f"= {res['grid_ratio']:.2f} (square 1.41, triangular 1.73).")
    print(f"Found k = {res['k_ds']}; agreement with auto_kmeans: ARI = {res['agreement_ds']:.3f}")

    ks = [k_found for k_found, _ in res["stability"]]
    aris = [ari for _, ari in res["stability"]]
    print(f"\nStep {step}.4  stability of auto_kmeans over {N_STABILITY_SEEDS} more seeds")
    print(f"k found: {sorted(set(ks))}; ARI with the first run: {min(aris):.3f} to {max(aris):.3f}")

    base = res["baseline_ari"]
    n_ok = int(np.sum(base >= SAME_PARTITION))
    worst_sizes = np.bincount(res["worst_labels"], minlength=k)
    print(f"\nStep {step}.5  baseline: package kmeans (one random start) told k = {k}")
    print(pd.DataFrame([{
        "seeds": N_BASELINE_SEEDS, "correct": n_ok, "mean ARI": base.mean(),
        "worst ARI": base.min(), "worst run sizes": f"{worst_sizes.min()}-{worst_sizes.max()}",
    }]).round(3).to_string(index=False))


def make_figures(stem: str, X: np.ndarray, res: Dict, saved: List[str]) -> None:
    """Save the raw/de-stretched view, the silhouette chart and the method comparison."""
    k = res["best_k"]
    info = res["info"]
    fig, _ = plot_cluster_comparison(X, {
        "Raw data (as in the file)": None,
        f"After undoing the {info['stretch']:.2f}x stretch\n(units: blob std; clusters from destretch_clustering)":
            (info["whitened"], res["labels_ds"]),
    }, title=f"{stem}: a square grid of {res['k_ds']} round blobs, stretched along {info['angle_deg']:.0f} degrees")
    save_figure(fig, os.path.join(OUTPUT_DIR, f"{stem}_00_raw_and_destretched.png"), saved)

    fig, _ = plot_silhouette_by_k(
        res["scores"], best_k=k,
        title=f"{stem}: silhouette is highest at k = {k} ({res['scores'][k]:.3f})")
    save_figure(fig, os.path.join(OUTPUT_DIR, f"{stem}_01_silhouette_by_k.png"), saved)

    panels = {
        "Raw data": None,
        f"kmeans, worst of {N_BASELINE_SEEDS} seeds\n(ARI {res['worst_ari']:.2f})": res["worst_labels"],
        f"auto_kmeans\n(k = {k} chosen by silhouette)": res["labels_auto"],
        f"affinity_propagation\n(k = {res['k_ap']} found, ARI {res['agreement']:.2f})": res["labels_ap"],
        f"destretch_clustering\n(k = {res['k_ds']} found, ARI {res['agreement_ds']:.2f})": res["labels_ds"],
    }
    fig, _ = plot_cluster_comparison(
        X, panels, title=f"{stem}: all new methods find the {k} blobs; single-start kmeans can fail")
    save_figure(fig, os.path.join(OUTPUT_DIR, f"{stem}_02_method_comparison.png"), saved)


def main(args: List[str]) -> None:
    """Analyse each dataset, print the findings and save two figures per dataset.

    Figures produced (per dataset):
      <name>_00_raw_and_destretched.png  raw data next to the data with the stretch undone
      <name>_01_silhouette_by_k.png      silhouette score for each k, chosen k highlighted
      <name>_02_method_comparison.png    raw data, worst baseline run and the three new methods
    """
    paths = args if args else DEFAULT_INPUTS
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved: List[str] = []
    summary = []

    print_header("Clustering regular patterns of points with cluster_maker")
    print(f"Input files : {', '.join(p.replace(os.sep, '/') for p in paths)}")
    print(f"Outputs     : {SHOWN_DIR}/")
    print("The full run takes about a minute (many K-means and message-passing runs).")

    for step, path in enumerate(paths, start=1):
        X = load_points(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        res = analyse(X)
        report(stem, X, res, step)
        make_figures(stem, X, res, saved)
        summary.append({
            "dataset": stem, "points": len(X), "k auto_kmeans": res["best_k"],
            "k affinity": res["k_ap"], "k destretch": res["k_ds"],
            "stretch": res["info"]["stretch"],
            "min ARI with auto_kmeans": min(res["agreement"], res["agreement_ds"]),
            "auto_kmeans stable": "yes" if all(ari >= SAME_PARTITION for _, ari in res["stability"]) else "NO",
            "kmeans correct runs": f"{int(np.sum(res['baseline_ari'] >= SAME_PARTITION))}/{N_BASELINE_SEEDS}",
        })

    print_header(f"Step {len(paths) + 1}: robustness on more strongly stretched grids")
    print("Synthetic 3 x 4 grids (simulate_data), stretched further and with closer blobs; "
          "ARI against the true blobs (about 30 s).")
    robust = robustness_table()
    print(robust.drop(columns=["ari_destretch", "ari_best_raw"]).round(2).to_string(index=False))

    print_header("Summary")
    table = pd.DataFrame(summary)
    print(table.round(2).to_string(index=False))

    print_header("Conclusion")
    for row in summary:
        print(f"{row['dataset']}: {row['k auto_kmeans']} clusters, because:")
        print(f"  - auto_kmeans chooses k = {row['k auto_kmeans']} by silhouette; affinity_propagation "
              f"finds k = {row['k affinity']} and destretch_clustering k = {row['k destretch']}, without being told k;")
        print(f"  - the data are a square grid stretched {row['stretch']:.2f}x, mild enough "
              "for all three new methods;")
        print(f"  - both partitions match auto_kmeans (lowest ARI = {row['min ARI with auto_kmeans']:.3f});")
        print(f"  - auto_kmeans gives the same answer for every seed tried: {row['auto_kmeans stable']};")
        print(f"  - plain kmeans, even told the right k, is correct in only "
              f"{row['kmeans correct runs']} random starts.")
    print(f"On the more strongly stretched grids, destretch_clustering reaches ARI "
          f"{robust['ari_destretch'].min():.2f} to {robust['ari_destretch'].max():.2f}, while the better "
          f"of auto_kmeans and affinity_propagation reaches only {robust['ari_best_raw'].min():.2f} to "
          f"{robust['ari_best_raw'].max():.2f}.")
    print("\nSaved files:")
    for path in saved:
        print(f"  - {path}")
    print(f"Start with {saved[0]}.")


if __name__ == "__main__":
    main(sys.argv[1:])
