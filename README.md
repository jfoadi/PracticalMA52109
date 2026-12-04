# cluster_maker
`cluster_maker` is a small educational Python package for generating
synthetic clustered data, clustering it, evaluating the results and
plotting them.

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
- **Data generation** (`dataframe_builder`): define cluster centres and
  simulate Gaussian clusters around them, with the true group of each point.
- **Analysis and export** (`data_analyser`, `data_exporter`): descriptive
  statistics, correlations, and export to CSV or formatted text.
- **Preprocessing** (`preprocessing`): select numeric feature columns and
  standardise them.
- **Clustering** (`algorithms`):
  - `kmeans`: a simple manual K-means;
  - `sklearn_kmeans`: a wrapper around scikit-learn's K-means;
  - `mst_clustering`: cuts the longest edges of the minimum spanning tree,
    so it finds separated clusters of any shape (such as regular patterns
    of blobs) and can choose the number of clusters by itself.
- **Evaluation** (`evaluation`): inertia, silhouette score, elbow curve,
  and agreement with known true groups (`cluster_agreement`).
- **Plotting** (`plotting_clustered`): 2D cluster plots and elbow curves.
- **One-call workflow** (`interface.run_clustering`): load a CSV, cluster
  it, evaluate, plot and optionally save the labelled data.

Every clustering algorithm takes a NumPy array of shape
`(n_samples, n_features)` and returns `(labels, centroids)`, so they can be
swapped freely.

## Quick example
```python
from cluster_maker import run_clustering

result = run_clustering(
    input_path="data/difficult_data02.csv",
    feature_cols=["X1", "X2"],
    algorithm="mst",      # or "kmeans", "sklearn_kmeans"
    k=None,               # "mst" only: choose the number of clusters
    standardise=False,
)
print(len(result["centroids"]), "clusters, silhouette",
      round(result["metrics"]["silhouette"], 3))
```

## Package root directory structure
- `cluster_maker` - Package directory  
- `demo`  – example scripts  
- `data`  - csv data files used by the demo scripts
- `tests` – basic unit tests using the standard library `unittest`
- `demo_output` - plots and files written by the demo scripts
- `EXPLANATION.md` - notes on the demo fixes, the dispersion experiment and
  the MST clustering algorithm

## Installation (local use)
From the root directory of the project (the directory containing *pyproject.toml*), run:

```bash
python -m pip install -e .
```

This installs the package in editable mode, making `cluster_maker` available for import. Changes to the Python source files take effect without reinstalling the package, so you can modify the code and re-run tests or demos directly.

Make sure you have activated the intended Python environment before installing the package.

## Running the tests
From the project root:

```bash
python -m unittest discover -s tests
```

## Demo scripts
Run each script from the project root. Plots are saved to `demo_output/`.

| Command | What it does |
|---|---|
| `python demo/cluster_plot.py data/demo_data.csv` | Reduces 4D data to 2D with PCA and clusters it with K-means. |
| `python demo/interactive_demo.py` | Menu-driven "clustering playground" for beginners: make data, cluster it and see the effect of your choices. |
| `python demo/cluster_experiment.py` | Experiment on how the spread of the data affects the area of K-means clusters. |
| `python demo/cluster_difficult.py` | Compares `mst_clustering` with K-means on the two "difficult" datasets. |

## Notes on pyproject.toml and the *.egg-info directory
This project includes a small file named *pyproject.toml*. You do not need to open or edit it. 
Its only purpose is to tell Python/pip that this folder is a valid installable package. Without it, the command `python -m pip install -e .` would fail.

When you run the installation command, pip automatically creates a directory called:

`cluster_maker.egg-info/`

This folder contains package metadata used internally by Python (file lists, version information, etc.). It is generated automatically and should not be edited.
