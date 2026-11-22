# Parliamentary Voting Network Analysis

A Python pipeline for analyzing parliamentary voting records with embedding methods,
clustering, and party-level statistical measures.

## Features

- PCA and PyTorch autoencoder embeddings
- Hierarchical and Leiden clustering
- Missing-vote handling and deputy participation filtering
- RAe fractionalization, Hix agreement, and adjusted Rand index metrics
- 2D visualizations and dendrogram exports
- Sliding-window and date-window analysis

## Project structure

```text
program.py          Main analysis pipeline
data_loading.py     CSV and JSON loading
preprocessing.py    Missing values, scaling, feature filtering, PCA
clustering.py       Hierarchical and Leiden clustering
autoencoder.py      Neural embedding implementation
analysis.py         Clustering metrics
visualization.py    Plots and dendrogram exports
utils.py            Result export helpers
tests/              Unit tests
```

## Setup

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
```

## Usage

Copy the example configuration and provide your own numeric voting matrix:

```powershell
Copy-Item example_program.ini program.ini
python program.py
```

The input CSV must start with a deputy identifier, a parliamentary-group column,
and optionally a party column, followed by numeric voting columns.
