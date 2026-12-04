# cluster_maker
`cluster_maker` is an educational Python package for simulating two-dimensional clustered data, clustering it, evaluating the result and plotting the clusters.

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
- Data simulation (`dataframe_builder`): clusters around chosen centres, optionally moved closer or stretched.
- Preprocessing and analysis (`preprocessing`, `data_analyser`): feature selection, standardisation, descriptive statistics and correlations.
- Clustering (`algorithms`): K-means (manual and scikit-learn), and for data in regular patterns `auto_kmeans`, `affinity_propagation` and `destretch_clustering`, which choose the number of clusters themselves.
- Evaluation (`evaluation`): inertia, silhouette score, elbow curve and adjusted Rand index.
- Plotting and export (`plotting_clustered`, `data_exporter`): cluster plots, elbow and silhouette plots, method comparisons, CSV and formatted text output.
- One-call workflow (`interface.run_clustering`): load a CSV, cluster, evaluate, plot and save the labelled data.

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

## Demo scripts
Run each from the project root. Figures and files go to `demo_output/<script name>/`, which is generated and ignored by git.

| Command | What it does |
|---|---|
| `python demo/cluster_plot.py` | reduces `data/demo_data.csv` to two principal components, clusters it with k-means (k = 3) and plots the clusters |
| `python demo/cluster_experiment.py` | shows how cluster dispersion affects the convex-hull area of k-means clusters (k = 3) |
| `python demo/cluster_difficult.py` | clusters the grid-shaped `difficult_data01.csv` and `difficult_data02.csv`, compares the new methods, and shows where each one breaks on stretched variants |
| `python demo/interactive_demo.py` | guided introduction to clustering, see below |

The unit tests run with `python -m unittest discover -s tests -v`.

## Interactive demo
`demo/interactive_demo.py` is a guided introduction to clustering for beginners: make a dataset, watch k-means step by step, guess the number of groups and check the guess, see why features must be standardised, and save a session report. Run it from the project root:

| Command | What it does |
|---|---|
| `python demo/interactive_demo.py` | menu; you type the answers |
| `python demo/interactive_demo.py --tour` | every lesson with scripted answers, no typing |
| `python demo/interactive_demo.py --groups 5 --spread loose --seed 7` | start the menu with your own dataset |
| `"1","5","loose","3","4","0" \| python demo/interactive_demo.py` | your own answers, no typing (PowerShell) |
| `printf "1\n5\nloose\n3\n4\n0\n" \| python demo/interactive_demo.py` | your own answers, no typing (Git Bash) |
| `python demo/interactive_demo.py --help` | list every option |

Figures and files are saved in `demo_output/interactive_demo/` (generated, and ignored by git).

## Notes on pyproject.toml and the *.egg-info directory
This project includes a small file named *pyproject.toml*. You do not need to open or edit it. 
Its only purpose is to tell Python/pip that this folder is a valid installable package. Without it, the command `python -m pip install -e .` would fail.

When you run the installation command, pip automatically creates a directory called:

`cluster_maker.egg-info/`

This folder contains package metadata used internally by Python (file lists, version information, etc.). It is generated automatically and should not be edited.