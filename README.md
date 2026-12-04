# cluster_maker
`cluster_maker` is a small Python package for learning and trying out clustering. It
covers making or loading data, preparing the features, grouping
the points with a clustering algorithm, checking how good the groups are, plotting
them, and saving the results.

## Allowed libraries
The package only uses:

- Python standard library  
- NumPy  
- pandas  
- matplotlib  
- SciPy  
- scikit-learn  

No other third-party libraries are required and/or are permitted.

## Main features
- **Making data** (`dataframe_builder`): choose some cluster centres and simulate
  points scattered around them (`define_dataframe_structure`, `simulate_data`).
- **Looking at data** (`data_analyser`): summary statistics and correlations.
- **Preparing features** (`preprocessing`): pick the columns to use, with clear errors
  if a column is missing or not numeric, and put them on the same scale
  (`select_features`, `standardise_features`).
- **Clustering** (`algorithms`):
  - K-means, either the package's own version (`kmeans`) or a wrapper around
    scikit-learn (`sklearn_kmeans`).
  - `density_clustering`, which works out the number of clusters by itself and is
    good at regular patterns of separate groups (like the `difficult_data` files),
    where K-means tends to merge or split groups.
- **Checking the results** (`evaluation`): inertia, silhouette score and the elbow
  curve (`compute_inertia`, `silhouette_score_sklearn`, `elbow_curve`).
- **Plotting** (`plotting_clustered`): clusters in 2D with their centres, and elbow
  plots (`plot_clusters_2d`, `plot_elbow`).
- **Saving results** (`data_exporter`): save to CSV or as a formatted text table.
- **All in one go** (`interface`): `run_clustering` loads a CSV, prepares the
  features, clusters, scores, plots and saves in a single call.

## Package root directory structure
- `cluster_maker` - Package directory  
- `demo`  – example scripts  
- `data`  - csv data files used by the demo scripts
- `tests` – basic unit tests using the standard library `unittest`

## Installation (local use)
From the root directory of the project (the directory containing *pyproject.toml*), run:

```bash
python -m pip install -e .
```

This installs the package in editable mode, making `cluster_maker` available for import. Changes to the Python source files take effect without reinstalling the package, so you can modify the code and re-run tests or demos directly.

Make sure you have activated the intended Python environment before installing the package.

## Notes on pyproject.toml and the *.egg-info directory
This project includes a small file named *pyproject.toml*. You do not need to open or edit it. 
Its only purpose is to tell Python/pip that this folder is a valid installable package. Without it, the command `python -m pip install -e .` would fail.

When you run the installation command, pip automatically creates a directory called:

`cluster_maker.egg-info/`

This folder contains package metadata used internally by Python (file lists, version information, etc.). It is generated automatically and should not be edited.

## Running the tests
From the project root:

```bash
python -m unittest discover -s tests -v
```

## Demo scripts
Run these from the project root. `cluster_plot.py` shows its plot in a window, and the other three save their plots in folders inside `demo_output/`.

| Command | What it does |
|---|---|
| `python demo/cluster_plot.py data/demo_data.csv` | Reduces four features to two with PCA, clusters them with K-means and shows the result |
| `python demo/interactive_demo.py` | A menu-based introduction to clustering for beginners: make data, choose k and the method, and see what happens |
| `python demo/cluster_experiment.py` | An experiment on how the spread of the data affects the area of K-means clusters |
| `python demo/cluster_difficult.py` | Shows `density_clustering` on the two `difficult_data` files and a simulated grid, compared with K-means |
