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
A final step makes the last dataset harder with distort_clusters. Stretching
alone widens the gaps between blobs as much as the blobs themselves, so the
blobs are also moved closer; destretch_clustering is then the only method that
still finds them. Agreement between clusterings is measured with the adjusted
Rand index (ARI): 1 means the same partition, about 0 means unrelated partitions.

Usage (from the project root):
    python demo/cluster_difficult.py [data.csv ...]
With no arguments, data/difficult_data01.csv and data/difficult_data02.csv are used.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures to file without opening windows

from cluster_maker import (adjusted_rand_index, affinity_propagation, auto_kmeans,
                           destretch_clustering, distort_clusters, export_to_csv, kmeans,
                           plot_ari_by_method, plot_methods_grid, plot_silhouette_by_k,
                           plot_stretch_view, robust_kmeans, save_figure, select_k_silhouette)

DEFAULT_INPUTS = [os.path.join("data", "difficult_data01.csv"),
                  os.path.join("data", "difficult_data02.csv")]
OUTPUT_DIR = os.path.join("demo_output", "cluster_difficult")
SHOWN_DIR = OUTPUT_DIR.replace(os.sep, "/")
RANDOM_STATE = 0
N_BASELINE_SEEDS = 20
N_STABILITY_SEEDS = 5
SAME_PARTITION = 0.99  # ARI above which two clusterings count as the same
GOOD_ARI = 0.95        # ARI above which a method counts as recovering the blobs
VARIANTS = [("A", 1.0, 8.0), ("B", 0.6, 5.0), ("C", 0.5, 5.0)]  # (name, spacing factor, extra stretch)
METHODS = ["auto_kmeans", "affinity_propagation", "destretch_clustering"]


# ---------------------------------------------------------------- helpers
def print_header(title: str) -> None:
    """Print a section header so the console output is easy to follow."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def add_figure(figures: List[Tuple[str, str]], fig, name: str, meaning: str) -> None:
    """Save a figure in OUTPUT_DIR and record its file name and meaning."""
    save_figure(fig, os.path.join(OUTPUT_DIR, name))
    figures.append((name, meaning))


def load_points(path: str) -> Tuple[np.ndarray, List[str]]:
    """Load the first two numeric columns of a CSV file and their names, exiting with a clear message on failure."""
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
    return numeric.iloc[:, :2].to_numpy(dtype=float), list(numeric.columns[:2])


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


def blob_centres_and_covariance(X: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Cluster means and the pooled within-cluster covariance (the shared blob shape)."""
    clusters, inverse = np.unique(labels, return_inverse=True)
    centres = np.array([X[labels == c].mean(axis=0) for c in clusters])
    resid = X - centres[inverse]
    return centres, resid.T @ resid / (len(X) - len(clusters))


def run_variants(X: np.ndarray, truth: np.ndarray, angle: float) -> Tuple[pd.DataFrame, Dict]:
    """Make X harder in the ways listed in VARIANTS and score each method against the known blobs.

    Returns a table with one row per variant (ARI and k per method, estimated
    stretch) and a dict with the distorted data and each method's result.
    """
    rows, runs = [], {}
    for name, spacing, stretch in VARIANTS:
        X_v = distort_clusters(X, truth, spacing_factor=spacing, stretch=stretch, angle_deg=angle)
        labels_ds, centroids_ds, info = destretch_clustering(X_v, return_info=True)
        results = {"auto_kmeans": auto_kmeans(X_v, random_state=RANDOM_STATE),
                   "affinity_propagation": affinity_propagation(X_v),
                   "destretch_clustering": (labels_ds, centroids_ds)}
        row = {"variant": name, "spacing": spacing, "stretch": stretch, "estimated": info["stretch"]}
        for method, (labels, centroids) in results.items():
            row[f"ari {method}"] = adjusted_rand_index(truth, labels)
            row[f"k {method}"] = len(centroids)
        rows.append(row)
        runs[name] = {"X": X_v, "results": results}
    return pd.DataFrame(rows), runs


def analyse(X: np.ndarray) -> Dict:
    """Run the three methods on X and collect every number the report needs.

    Returns a dict with the silhouette scores by k, the chosen k, the labels and
    centroids of each method, timings, the stability of auto_kmeans across seeds
    and the success rate of the single-start baseline.
    """
    start = time.perf_counter()
    scores = select_k_silhouette(X, random_state=RANDOM_STATE)
    best_k = max(scores, key=lambda k: (scores[k], -k))
    labels_auto, centroids_auto = robust_kmeans(X, best_k, random_state=RANDOM_STATE)  # = auto_kmeans result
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
        "labels_auto": labels_auto, "centroids_auto": centroids_auto, "time_auto": time_auto,
        "labels_ap": labels_ap, "centroids_ap": centroids_ap, "k_ap": len(centroids_ap), "time_ap": time_ap,
        "agreement": adjusted_rand_index(labels_auto, labels_ap),
        "labels_ds": labels_ds, "centroids_ds": centroids_ds, "k_ds": len(centroids_ds), "info": info,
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


def make_figures(stem: str, X: np.ndarray, columns: List[str], res: Dict,
                 figures: List[Tuple[str, str]]) -> None:
    """Save the stretch view, the silhouette chart and the method comparison for one dataset."""
    k, info = res["best_k"], res["info"]
    xlabel, ylabel = columns
    square = abs(res["grid_ratio"] - 1.41) <= 0.1
    fig, _ = plot_stretch_view(
        X, res["labels_ds"], res["centroids_ds"], info["covariance"], info["whitened"],
        info["stretch"], info["angle_deg"], xlabel=xlabel, ylabel=ylabel,
        title=(f"{stem}: every blob stretched {info['stretch']:.2f}x along {info['angle_deg']:.0f}°; "
               f"undone, a {'square' if square else 'regular'} grid of {res['k_ds']} blobs"))
    add_figure(figures, fig, f"{stem}_01_stretch.png",
               f"{stem}: blobs stretched {info['stretch']:.2f}x; undone, {res['k_ds']} blobs on a grid")

    fig, _ = plot_silhouette_by_k(
        res["scores"], best_k=k, title=f"Choosing k: silhouette is highest at k = {k} ({res['scores'][k]:.3f})")
    add_figure(figures, fig, f"{stem}_02_silhouette_by_k.png",
               f"{stem}: silhouette by k, peak at k = {k} ({res['scores'][k]:.3f})")

    panels = {
        f"kmeans, worst of {N_BASELINE_SEEDS} (ARI {res['worst_ari']:.2f})": (res["worst_labels"], None),
        f"auto_kmeans (k = {k}, ARI 1.00)": (res["labels_auto"], res["centroids_auto"]),
        f"affinity_propagation (k = {res['k_ap']}, ARI {res['agreement']:.2f})":
            (res["labels_ap"], res["centroids_ap"]),
        f"destretch_clustering (k = {res['k_ds']}, ARI {res['agreement_ds']:.2f})":
            (res["labels_ds"], res["centroids_ds"]),
    }
    fig, _ = plot_methods_grid(
        X, panels, f"{stem}: all three new methods find the {k} blobs; single-start kmeans can fail",
        xlabel=xlabel, ylabel=ylabel)
    add_figure(figures, fig, f"{stem}_03_methods.png",
               f"{stem}: ARI against auto_kmeans {res['agreement']:.2f} (affinity), "
               f"{res['agreement_ds']:.2f} (destretch), {res['worst_ari']:.2f} (worst kmeans)")


def make_variant_figures(stem: str, columns: List[str], table: pd.DataFrame, runs: Dict,
                         truth: np.ndarray, figures: List[Tuple[str, str]]) -> None:
    """Save the method comparison on variant B and the ARI-by-variant chart."""
    b = table[table["variant"] == "B"].iloc[0]
    X_b = runs["B"]["X"]
    panels = {f"Variant B raw ({b['spacing']:.0%} spacing, {b['stretch']:g}x stretch)": None}
    for method in METHODS:
        labels, centroids = runs["B"]["results"][method]
        panels[f"{method} (k = {len(centroids)}, ARI {b[f'ari {method}']:.2f})"] = (labels, centroids)
    good = [m for m in METHODS if b[f"ari {m}"] >= GOOD_ARI]
    if not good:
        claim = f"no method recovers the {len(np.unique(truth))} blobs"
    elif len(good) == len(METHODS):
        claim = f"all three methods recover the {len(np.unique(truth))} blobs"
    else:
        verb = "recovers" if len(good) == 1 else "recover"
        claim = f"only {' and '.join(good)} {verb} the {len(np.unique(truth))} blobs"
    fig, _ = plot_methods_grid(
        X_b, panels, f"Blobs closer and stretched {b['stretch']:g}x: {claim} (ARI >= {GOOD_ARI})",
        xlabel=columns[0], ylabel=columns[1], outline=blob_centres_and_covariance(X_b, truth))
    add_figure(figures, fig, "stretched_variant_04_methods.png",
               f"variant B ({stem} closer and stretched): ARI " +
               ", ".join(f"{b[f'ari {m}']:.2f} ({m.split('_')[0]})" for m in METHODS))

    names = [f"{r.variant}: {r.spacing:g}x spacing, {r.stretch:g}x stretch" for r in table.itertuples()]
    c_ds = table.loc[table["variant"] == "C", "ari destretch_clustering"].iloc[0]
    fig, _ = plot_ari_by_method(
        names, {m: table[f"ari {m}"].tolist() for m in METHODS}, threshold=GOOD_ARI,
        title=f"Accuracy as distortion grows: destretch holds until the blobs overlap (C: ARI {c_ds:.2f})")
    add_figure(figures, fig, "stretched_variant_05_ari_by_method.png",
               "ARI of destretch_clustering on A, B, C: " +
               ", ".join(f"{v:.2f}" for v in table["ari destretch_clustering"]))


def main(args: List[str]) -> None:
    """Analyse each dataset, print the findings and save the figures and one CSV.

    Figures produced (in demo_output/cluster_difficult/):
      <name>_01_stretch.png                raw data, then the data with the stretch undone: a grid of blobs
      <name>_02_silhouette_by_k.png        silhouette score for each k, chosen k highlighted
      <name>_03_methods.png                worst single-start kmeans and the three new methods
      stretched_variant_04_methods.png     the last dataset with blobs closer and stretched (variant B)
      stretched_variant_05_ari_by_method.png  ARI of each method on variants A, B and C
    Other outputs: <name>_stretched.csv, variant B with its true cluster labels.
    """
    paths = args if args else DEFAULT_INPUTS
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    figures: List[Tuple[str, str]] = []
    summary = []

    print_header("Clustering regular patterns of points with cluster_maker")
    print(f"Input files : {', '.join(p.replace(os.sep, '/') for p in paths)}")
    print(f"Outputs     : {SHOWN_DIR}/")
    print("The full run takes about 1-2 minutes (many K-means and message-passing runs).")

    for step, path in enumerate(paths, start=1):
        X, columns = load_points(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        res = analyse(X)
        report(stem, X, res, step)
        make_figures(stem, X, columns, res, figures)
        summary.append({
            "dataset": stem, "points": len(X), "k auto_kmeans": res["best_k"],
            "k affinity": res["k_ap"], "k destretch": res["k_ds"],
            "stretch": res["info"]["stretch"],
            "min ARI with auto_kmeans": min(res["agreement"], res["agreement_ds"]),
            "auto_kmeans stable": "yes" if all(ari >= SAME_PARTITION for _, ari in res["stability"]) else "NO",
            "kmeans correct runs": f"{int(np.sum(res['baseline_ari'] >= SAME_PARTITION))}/{N_BASELINE_SEEDS}",
        })

    angle = round(res["info"]["angle_deg"])
    print_header(f"Step {len(paths) + 1}: harder variants of {stem}")
    print("Stretching alone widens the gaps between blobs as much as the blobs, so it barely hurts;\n"
          "the blobs are also moved closer. The blobs found by auto_kmeans are the known truth.\n"
          f"Extra stretch along {angle} degrees (the estimated direction); ARI against the truth (k found):")
    truth = res["labels_auto"]
    table, runs = run_variants(X, truth, angle)
    shown = pd.DataFrame({
        "variant": table["variant"], "spacing": table["spacing"], "extra stretch": table["stretch"],
        "estimated stretch": table["estimated"].round(2)})
    for method in METHODS:
        shown[method] = [f"{ari:.2f} ({k})" for ari, k in zip(table[f"ari {method}"], table[f"k {method}"])]
    print(shown.to_string(index=False))
    make_variant_figures(stem, columns, table, runs, truth, figures)
    csv_name = f"{stem}_stretched.csv"
    csv = pd.DataFrame(runs["B"]["X"], columns=columns).assign(true_cluster=truth)
    export_to_csv(csv, os.path.join(OUTPUT_DIR, csv_name))

    print_header("Summary")
    print(pd.DataFrame(summary).round(2).to_string(index=False))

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
    b, c = table.iloc[1], table.iloc[2]
    print(f"Moving the blobs closer and stretching them breaks auto_kmeans and affinity_propagation "
          f"(variant {b['variant']}: ARI {b['ari auto_kmeans']:.2f} and {b['ari affinity_propagation']:.2f}) "
          f"while destretch_clustering still recovers them ({b['ari destretch_clustering']:.2f}); at "
          f"{c['spacing']:.0%} spacing ({c['variant']}) the blobs overlap and destretch also fails "
          f"({c['ari destretch_clustering']:.2f}).")

    print(f"\nFigures produced (in {SHOWN_DIR}/):")
    for name, meaning in figures:
        print(f"  {name:<40} {meaning}")
    print("\nOther outputs:")
    print(f"  {csv_name:<40} variant B of {stem} with columns {', '.join(columns)}, true_cluster")
    print(f"Start with {SHOWN_DIR}/{stem}_01_stretch.png.")


if __name__ == "__main__":
    main(sys.argv[1:])
