<div align="center">

# Clustering

K-Means · Intra-cluster Variance · Choosing K · Gaussian Mixtures · Ward Clustering

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)

[Unsupervised Learning](../README.md) · [Machine Learning](../../machine_learning/README.md) · [Repository](../../README.md)

</div>

## Overview

Clustering groups similar observations without using target labels. This project implements K-means with NumPy, measures how tightly points gather around their centroids, compares candidate cluster counts, and fits Gaussian mixture models (GMMs).

Tasks 0–9 use NumPy. Tasks 10–12 use scikit-learn and SciPy to fit clusters and Matplotlib to display a dendrogram.

## Goal

Given a dataset, initialize cluster centers, assign observations to their nearest center, update the centers, and compare the resulting partitions. Use those centers as the starting means for a Gaussian mixture model.

## Learning objectives

After this project you can explain:

- How K-means alternates between assigning points and updating centroids.
- How to sample initial centroids within the bounds of each feature.
- Why an empty cluster needs a new centroid.
- How broadcasting computes distances without looping over data points.
- How total intra-cluster variance helps compare candidate values of K.
- How hard cluster assignments differ from GMM membership probabilities.
- What mixture priors, means, and covariance matrices represent.

## The path through the project

```mermaid
flowchart TD
    A[Dataset X] --> B[0: Initialize centroids]
    B --> C[1: Assign points to nearest centroid]
    C --> D[Update means and reinitialize empty clusters]
    D --> E{Centroids unchanged or iteration limit reached?}
    E -->|No| C
    E -->|Yes| F[Return centroids and labels]
    F --> G[2: Calculate intra-cluster variance]
    G --> H[3: Compare candidate cluster counts]
    F --> I[4: Initialize GMM parameters]
    I --> J[5–8: Fit the mixture with EM]
    J --> K[9: Compare models using BIC]
    A --> L[10–11: Fit K-means and GMM with scikit-learn]
    A --> M[12: Build a Ward dendrogram]
```

## Key ideas at a glance

| Quantity | Shape | Meaning |
|---|---|---|
| `X` | `(n, d)` | Dataset with `n` observations and `d` features |
| `C` | `(k, d)` | K-means centroids |
| `clss` | `(n,)` | Index of the nearest centroid for each observation |
| `pi` | `(k,)` | GMM priors, initialized to `1 / k` |
| `m` | `(k, d)` | GMM means, initialized using K-means |
| `S` | `(k, d, d)` | GMM covariance matrices, initialized as identities |

### K-means and variance

K-means assigns each observation to the closest centroid using Euclidean distance and updates each nonempty cluster's centroid to the mean of its assigned observations. An empty cluster receives a new uniformly sampled centroid. Iteration stops when the centroids are unchanged or the iteration limit is reached.

The total intra-cluster variance used here is the sum of squared distances to the nearest centroid:

$$
V(X, C) = \sum_{i=1}^{n} \min_{0 \leq j < k} \lVert x_i - C_j \rVert_2^2
$$

This is also called inertia; it is a total rather than a variance normalized by the number of observations.

### Choosing K

`optimum_k` runs K-means for every cluster count from `kmin` through `kmax`, inclusive. If `kmax` is `None`, it defaults to the number of observations. At least two different cluster counts must be evaluated.

For each candidate, it returns the reduction relative to the smallest tested cluster count:

$$
\Delta V_k = V_{k_{\min}} - V_k
$$

Plot these reductions against K and look for diminishing improvements. The function returns the results for inspection; selecting K remains a separate decision. Individual runs can converge to different local minima, so their variances need not decrease at every step.

### Gaussian mixture initialization

Task 4 sets equal priors, uses K-means centroids as component means, and creates one identity covariance matrix per component. The expectation step uses Gaussian densities to assign each point a probability for each component. The maximization step uses these probabilities as weights to update the parameters. EM stops when the absolute change in log likelihood is at most `tol` or the iteration limit is reached. For numerically singular covariances, the EM loop adds a small diagonal adjustment.

### Model selection and hierarchical clustering

For a full covariance model, the number of free parameters is $p = (k-1) + kd + kd(d+1)/2$. Task 9 selects the smallest BIC, computed as $p \ln(n) - 2\ell$ for total log likelihood $\ell$. The search requires `1 <= kmin < kmax <= n` and includes both endpoints. By default, `kmax=n`. Set a smaller upper bound for large datasets.

Ward clustering merges the pair of groups that produces the smallest increase in within-cluster sum of squares. Task 12 cuts the resulting tree at distance `dist` and displays the dendrogram.

## Requirements

- Python 3 and NumPy; the repository's documented environment uses Python 3.10 on Ubuntu 22.04.
- Tasks 10 and 11 require scikit-learn. Task 12 requires SciPy and Matplotlib.
- Python files start with `#!/usr/bin/env python3`, include module and function docstrings, and pass `pycodestyle`.
- Tasks 0, 2, 4 and 5 use no loops. Tasks 1 and 3 allow two loops each. Tasks 6–9 allow one loop each.
- Task 0 contains one `numpy.random.uniform` call. Task 1 contains two call sites: initial sampling and empty-cluster reinitialization. Runtime calls depend on how many empty clusters occur.
- Tasks 3 and 4 import the required functions from the earlier numbered modules.

## Tasks

| # | File | Function | What it does |
|---|---|---|---|
| 0 | [0-initialize.py](./0-initialize.py) | `initialize(X, k)` | Samples `k` centroids uniformly between each feature's minimum and maximum |
| 1 | [1-kmeans.py](./1-kmeans.py) | `kmeans(X, k, iterations=1000)` | Returns cluster centroids and nearest-centroid labels |
| 2 | [2-variance.py](./2-variance.py) | `variance(X, C)` | Calculates the total squared distance to the nearest centroid |
| 3 | [3-optimum.py](./3-optimum.py) | `optimum_k(X, kmin=1, kmax=None, iterations=1000)` | Returns K-means results and variance reductions for candidate cluster counts |
| 4 | [4-initialize.py](./4-initialize.py) | `initialize(X, k)` | Returns equal priors, K-means means, and identity covariance matrices |
| 5 | [5-pdf.py](./5-pdf.py) | `pdf(X, m, S)` | Returns one density per observation with a floor of `1e-300` |
| 6 | [6-expectation.py](./6-expectation.py) | `expectation(X, pi, m, S)` | Returns responsibilities of shape `(k, n)` and total log likelihood |
| 7 | [7-maximization.py](./7-maximization.py) | `maximization(X, g)` | Updates priors, means and covariances |
| 8 | [8-EM.py](./8-EM.py) | `expectation_maximization(X, k, iterations=1000, tol=1e-5, verbose=False)` | Fits a GMM and returns parameters, responsibilities and log likelihood |
| 9 | [9-BIC.py](./9-BIC.py) | `BIC(X, kmin=1, kmax=None, iterations=1000, tol=1e-5, verbose=False)` | Returns the best count and parameters plus likelihoods and BIC scores in ascending order of k |
| 10 | [10-kmeans.py](./10-kmeans.py) | `kmeans(X, k)` | Returns scikit-learn centroids and labels |
| 11 | [11-gmm.py](./11-gmm.py) | `gmm(X, k)` | Returns mixture parameters, labels and one BIC score for the supplied k |
| 12 | [12-agglomerative.py](./12-agglomerative.py) | `agglomerative(X, dist)` | Displays a colored Ward dendrogram and returns labels |

Tasks 0–9 return one `None` per output on failure. Tasks 10–12 use the libraries' own input validation.

## Getting Started

Install the dependencies and enter this directory from the repository root:

```bash
python3 -m pip install numpy scipy scikit-learn matplotlib pycodestyle
cd unsupervised_learning/clustering
```

Run this example in a Python interpreter or save it as a script in this directory. Numbered module names are loaded with `__import__`.

```python
import numpy as np

kmeans = __import__('1-kmeans').kmeans
variance = __import__('2-variance').variance
optimum_k = __import__('3-optimum').optimum_k
initialize_gmm = __import__('4-initialize').initialize

np.random.seed(0)
X = np.array([[0., 0.], [0., 2.], [10., 10.], [10., 12.]])

C, clss = kmeans(X, 2)
print("Centroids:\n", C)
print("Labels:", clss)
print("Variance:", variance(X, C))

results, d_vars = optimum_k(X, kmin=1, kmax=3)
print("Variance reductions:", d_vars)

pi, m, S = initialize_gmm(X, 2)
print("Priors:", pi)
print("Means:\n", m)
print("Covariances:\n", S)
```

Set the NumPy seed before a run to reproduce its random initialization. Feature scales affect Euclidean distance, so consider scaling features when their units differ.

Check the implemented files' style with:

```bash
pycodestyle *.py
```

## Resources

- [Unsupervised Learning overview](../README.md): clustering methods, evaluation metrics, and data preparation.
- [Machine Learning overview](../../machine_learning/README.md): related projects in this repository.

