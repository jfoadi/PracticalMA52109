# cluster_maker
`cluster_maker` is a ...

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
- ... 
- ...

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