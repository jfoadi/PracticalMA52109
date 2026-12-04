# cluster_maker
`cluster_maker` is an educational Python package for generating synthetic
datasets, applying clustering algorithms, and evaluating and visualising
clustering results.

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
- Generate and analyse synthetic datasets, preprocess features, and export results.
- Apply manual or scikit-learn K-means, select clusterings using silhouette
  scores, evaluate results, and visualise clusters.
- Explore projection-based clustering for two-dimensional data arranged in
  regular, grid-like patterns.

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

## Running demos
Run these commands from the project root after activating the environment and
installing the package.

```bash
python demo/cluster_plot.py data/demo_data.csv
python -m demo.interactive_demo
python -m demo.cluster_experiment
python -m demo.cluster_difficult
```

The interactive demo prompts you to choose data and clustering options. The
other demos run with their configured datasets and settings. Plot windows may
remain open until you close them; some demos also save plots in `demo_outputs/`.


## Running tests
Run the unit tests with:

```bash
python -m unittest discover -s tests -v
```

## Notes on pyproject.toml and the *.egg-info directory
This project includes a small file named *pyproject.toml*. You do not need to open or edit it. 
Its only purpose is to tell Python/pip that this folder is a valid installable package. Without it, the command `python -m pip install -e .` would fail.

When you run the installation command, pip automatically creates a directory called:

`cluster_maker.egg-info/`

This folder contains package metadata used internally by Python (file lists, version information, etc.). It is generated automatically and should not be edited.