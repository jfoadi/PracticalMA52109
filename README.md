# cluster_maker

`cluster_maker` is a small, educational Python package for clustering analysis. It covers the full workflow: generating or loading data, preparing features, running clustering algorithms, evaluating results, and saving visualisations.

## Allowed libraries

The package only uses:

- Python standard library
- NumPy
- pandas
- matplotlib
- SciPy
- scikit-learn

No other third-party libraries are required or permitted.

## Main features

- **Data generation**: define cluster centres and simulate Gaussian clustered data (`define_dataframe_structure`, `simulate_data`).
- **Preprocessing**: select numeric feature columns with clear errors for missing or non-numeric columns, and standardise features (`select_features`, `standardise_features`).
- **Clustering algorithms**:
  - K-means, both a manual implementation (`kmeans`) and a wrapper around scikit-learn (`sklearn_kmeans`);
  - Adaptive Density Peaks (`compute_density_peaks`, `density_peak_clustering`), a pure-NumPy algorithm designed for regular 2D point patterns and lattices with automatic cluster-count detection (`k=None`).
- **Evaluation**: inertia, silhouette score, and elbow curves (`compute_inertia`, `silhouette_score_sklearn`, `elbow_curve`).
- **Plotting**: 2D cluster plots with centroids and elbow plots (`plot_clusters_2d`, `plot_elbow`).
- **High-level interface**: `run_clustering` runs load → select → standardise → cluster → evaluate → plot → export in one call, supporting `algorithm="kmeans"`, `"sklearn_kmeans"`, or `"density_peaks"`.
- **Export and analysis**: descriptive statistics, correlations, and CSV or formatted-text export (`calculate_descriptive_statistics`, `calculate_correlation`, `export_to_csv`, `export_formatted`).

## Repository structure

- `cluster_maker/` — core Python package
- `data/` — CSV datasets (`demo_data.csv`, `difficult_data01.csv`, `difficult_data02.csv`)
- `demo/` — runnable demonstration and experiment scripts
- `demo_output/` — output folder where scripts save plots and CSVs without halting execution
- `tests/` — `unittest` test suite (`test_interface.py`, `test_density_peaks.py`)
- `EXPLANATION.md` — explanation of Task 2 bug fixes and Task 4 dispersion experiment findings

## Installation (local use)

From the root directory of the project (the directory containing `pyproject.toml`), activate your Python environment and run:

```bash
python -m pip install -e .
```

This installs `cluster_maker` in editable mode so edits take effect immediately without reinstalling.

## Running unit tests

From the project root, run:

```bash
python -m unittest discover -s tests -v
```

## Running the demo scripts

All scripts should be launched from the project root. Figures are saved automatically under `demo_output/` using a non-blocking backend so execution never pauses on plot windows.

1. **PCA + K-means clustering demo (Task 2):**
   ```bash
   python demo/cluster_plot.py data/demo_data.csv
   ```
   Saves the 2D PCA cluster plot to `demo_output/cluster_plot/`.

2. **Interactive undergraduate tutorial (Task 3):**
   ```bash
   python demo/interactive_demo.py
   ```
   Guides the user through choosing or generating a dataset, varying `k`, toggling standardisation, comparing runs, and saving plots to `demo_output/interactive_demo/`. Press `Ctrl+C` or enter `q` at the menu to exit cleanly.

3. **Dispersion vs. cluster area experiment (Task 4):**
   ```bash
   python demo/cluster_experiment.py
   ```
   Measures 2D K-means convex hull areas across dispersion levels and saves summary tables and figures to `demo_output/cluster_experiment/`.

4. **Regular-pattern clustering demo (Task 5):**
   ```bash
   python demo/cluster_difficult.py
   ```
   Runs `density_peak_clustering` on `data/difficult_data01.csv` and `data/difficult_data02.csv` (or any custom CSV paths passed as arguments), compares against manual `kmeans`, checks generalisation on unseen lattices, and saves outputs to `demo_output/cluster_difficult/`.

## Notes on `pyproject.toml` and `*.egg-info`

`pyproject.toml` configures `cluster_maker` as an installable package and does not need to be edited. Running `pip install -e .` generates `cluster_maker.egg-info/` containing local package metadata, which should not be edited or committed.