<div align="center">

# Unsupervised Learning

Clustering · Dimensionality Reduction · Density Estimation · Anomaly Detection

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)

[Repository](https://github.com/Mateos06/holbertonschool-machine_learning) · [Overview](#overview) · [Experiments](#experimental-results) · [Getting Started](#getting-started)

</div>

## Overview

Unsupervised learning discovers patterns, relationships and underlying structure in data without requiring target labels during training. Rather than predicting a known outcome, these methods can group similar observations, compress high-dimensional features, estimate probability distributions or identify unusual samples.

This README covers the major techniques, their mathematical foundations, evaluation methods and a reproducible synthetic-data benchmark. The method list is a learning roadmap, not a claim that every algorithm has already been implemented in this repository.

```mermaid
flowchart TD
    A[Unlabeled data X] --> B[Explore and preprocess]
    B --> C{Learning objective}
    C -->|Discover groups| D[Clustering]
    C -->|Reduce features| E[Dimensionality reduction]
    C -->|Estimate distributions| F[Density estimation]
    C -->|Find unusual samples| G[Anomaly detection]
    D --> H[Cluster labels and profiles]
    E --> I[Compact representations]
    F --> J[Probabilities and densities]
    G --> K[Anomaly scores]
    H --> L[Evaluate and interpret]
    I --> L
    J --> L
    K --> L
```

## Learning Roadmap

| Method | Category | Key concept | Typical use |
|---|---|---|---|
| [K-Means](#1-k-means-clustering) | Clustering | Centroid-based partitioning | Customer segmentation |
| [Hierarchical Clustering](#2-hierarchical-clustering) | Clustering | Nested cluster structure | Exploratory grouping |
| [DBSCAN](#3-dbscan) | Clustering | Density-connected regions | Irregular clusters and noise |
| [Gaussian Mixture Models](#4-gaussian-mixture-models-gmm) | Probabilistic clustering | Soft assignments and EM | Overlapping populations |
| [PCA](#5-principal-component-analysis-pca) | Dimensionality reduction | Maximum-variance directions | Compression and visualization |
| [t-SNE and UMAP](#6-nonlinear-dimensionality-reduction) | Dimensionality reduction | Neighborhood preservation | Exploring embeddings |
| [Isolation Forest](#7-anomaly-detection) | Anomaly detection | Random isolation | Unusual transactions or sensor readings |

## Supervised vs. Unsupervised Learning

| Property | Supervised | Unsupervised |
|---|---|---|
| Training data | Features and targets | Features without target labels |
| Objective | Predict an outcome | Discover structure |
| Examples | Regression, classification | Clustering, PCA, density estimation |
| Evaluation | Accuracy, F1, RMSE, etc. | Silhouette, stability, explained variance, etc. |
| Output | Predictions | Groups, representations, scores |

## 1. K-Means Clustering

K-Means partitions observations into `K` groups. Each observation is assigned to its closest centroid, and centroids are recalculated as the mean of their assigned points. The algorithm repeats until convergence or an iteration limit.

**Objective function** — minimize within-cluster squared distances:

$$
J=\sum_{j=1}^{K}\sum_{x_i\in C_j}\|x_i-\mu_j\|_2^2
$$

Here, $C_j$ is cluster $j$ and $\mu_j$ is its centroid. Smaller inertia indicates more compact groups for a fixed dataset and number of clusters; it is not proof of meaningful groups.

```mermaid
flowchart TD
    A[Choose K] --> B[Initialize centroids]
    B --> C[Assign points to nearest centroid]
    C --> D[Update centroids using cluster means]
    D --> E{Converged or iteration limit?}
    E -->|No| C
    E -->|Yes| F[Return clusters and centroids]
```

**Key parameters:** `n_clusters`, `n_init`, `max_iter`, `random_state`.

**Strengths:** simple, efficient and interpretable. **Limitations:** requires K in advance, is sensitive to scaling and outliers, and generally favors compact clusters rather than arbitrary shapes.

### Selecting K

The elbow method examines inertia for several K values. Look for a point where additional clusters offer diminishing improvement, then compare silhouette scores and domain usefulness. The elbow can be ambiguous.

## 2. Hierarchical Clustering

Agglomerative clustering starts with one cluster per observation and repeatedly merges the closest clusters according to a linkage criterion. The hierarchy can be displayed as a dendrogram and cut at a selected level.

```mermaid
flowchart TD
    R[All observations] --> A[Group A]
    R --> B[Group B]
    A --> A1[Observation 1]
    A --> A2[Observation 2]
    B --> B1[Observation 3]
    B --> B2[Observation 4]
```

The diagram illustrates the resulting hierarchy; agglomerative fitting constructs it from the bottom up.

| Linkage | Merge criterion |
|---|---|
| Single | Minimum pairwise distance |
| Complete | Maximum pairwise distance |
| Average | Mean pairwise distance |
| Ward | Smallest increase in within-cluster sum of squares |

Hierarchical clustering is useful when nested relationships matter, but standard implementations can be costly for large datasets. Ward linkage requires Euclidean distance.

## 3. DBSCAN

Density-Based Spatial Clustering of Applications with Noise identifies clusters as connected dense regions. Unlike K-Means, it does not require the number of clusters beforehand and can identify irregularly shaped groups.

A point is a core point when its epsilon-neighborhood contains at least `min_samples` observations (including itself):

$$
N_{\varepsilon}(x_i)=\{x_j:d(x_i,x_j)\leq\varepsilon\}
$$

```mermaid
flowchart TD
    A[Inspect a point] --> B{Enough neighbors within eps?}
    B -->|Yes| C[Core point]
    B -->|No| D{Reachable from a core point?}
    D -->|Yes| E[Border point]
    D -->|No| F[Noise point]
    C --> G[Expand density-connected cluster]
    E --> G
    F --> H[Label -1]
```

`eps` defines the neighborhood radius; `min_samples` controls the density requirement. A small radius may split clusters or classify many points as noise. A large radius may merge distinct groups. DBSCAN can struggle with substantially varying cluster densities and high-dimensional distances.

## 4. Gaussian Mixture Models (GMM)

A GMM represents the data as a weighted mixture of Gaussian distributions. Unlike hard centroid assignments, it estimates the probability that an observation belongs to each component.

$$
p(x)=\sum_{k=1}^{K}\pi_k\mathcal{N}(x\mid\mu_k,\Sigma_k),\qquad \sum_{k=1}^{K}\pi_k=1
$$

$\pi_k$ is the mixing weight, $\mu_k$ the mean and $\Sigma_k$ the covariance matrix of component $k$.

### Expectation-Maximization (EM)

```mermaid
flowchart LR
    A[Initialize parameters] --> B[E-step: membership probabilities]
    B --> C[M-step: update weights, means and covariances]
    C --> D{Converged?}
    D -->|No| B
    D -->|Yes| E[Final mixture model]
```

GMMs can model overlapping or elliptical groups. They require a chosen number of components, are sensitive to initialization and may poorly fit non-Gaussian structures. AIC and BIC can help compare candidate mixture models on the same dataset.

## 5. Principal Component Analysis (PCA)

PCA transforms correlated features into orthogonal directions, ordered by the variance they explain. Keeping the first few components reduces dimensionality while preserving as much variance as possible under a linear orthogonal projection.

For centered data $X_c$ and its leading eigenvectors $W_k$:

$$
S=\frac{1}{n-1}X_c^TX_c,\qquad Z=X_cW_k
$$

The cumulative explained variance ratio measures the fraction of total variance captured by the retained components:

$$
R_k=\frac{\sum_{i=1}^{k}\lambda_i}{\sum_{i=1}^{d}\lambda_i}
$$

```mermaid
flowchart LR
    A[Original features] --> B[Center or standardize]
    B --> C[Compute principal directions using SVD or eigendecomposition]
    C --> D[Select top K components]
    D --> E[Project data]
    E --> F[Lower-dimensional representation]
```

PCA is useful for compression, visualization and preprocessing correlated features. Standardize when feature units differ and each feature should have comparable influence. PCA captures linear structure; high explained variance does not necessarily imply preservation of predictive information.

## 6. Nonlinear Dimensionality Reduction

| Method | Main idea | Considerations |
|---|---|---|
| t-SNE | Preserve local neighborhood similarities in a low-dimensional embedding | Primarily visualization; global distances and apparent cluster sizes may mislead |
| UMAP | Construct a neighborhood graph and optimize a low-dimensional representation | Sensitive to neighborhood settings; global geometry is not guaranteed |
| PCA | Linear projection maximizing retained variance | Fast, interpretable and useful as a baseline |

Useful parameters include `perplexity` for t-SNE and `n_neighbors` / `min_dist` for UMAP. Visual separation alone is not evidence of valid underlying classes. UMAP requires the optional `umap-learn` package.

## 7. Anomaly Detection

Anomaly detection identifies observations that differ substantially from normal patterns. Isolation Forest uses random feature splits; unusual observations tend to require fewer splits to isolate.

```mermaid
flowchart LR
    A[Unlabeled observations] --> B[Fit isolation trees]
    B --> C[Measure isolation path lengths]
    C --> D[Compute anomaly scores]
    D --> E[Apply decision threshold]
    E --> F[Flag unusual observations for review]
```

An anomaly is not automatically an error or fraud. Threshold selection, domain knowledge and validation on known examples are essential when deploying such a system.

## Data Preparation and Evaluation

```mermaid
flowchart TD
    A[Raw data] --> B[Inspect missing values and distributions]
    B --> C[Impute or remove invalid observations]
    C --> D[Encode and scale features as appropriate]
    D --> E[Fit candidate unsupervised methods]
    E --> F[Evaluate quality and stability]
    F --> G{Structure useful and credible?}
    G -->|No| H[Revisit features and parameters]
    H --> E
    G -->|Yes| I[Interpret clusters or components]
    I --> J[Document results and limitations]
```

Distance-based algorithms can be dominated by variables with large numerical scales. Standard scaling transforms feature $x$ using its mean and standard deviation:

$$
z=\frac{x-\mu}{\sigma}
$$

For a downstream predictive pipeline, fit preprocessing and dimensionality reduction on training data only, then transform validation and test data. Pure exploratory analysis may fit the full dataset, but its findings are not independent test results.

### Evaluation metrics

| Metric | Interpretation | Preferred direction |
|---|---|---|
| Inertia | Within-cluster squared distances | Lower for fixed K and dataset |
| Silhouette score | Cohesion versus separation | Higher (range -1 to 1) |
| Davies-Bouldin index | Average similarity to the most similar other cluster | Lower |
| Calinski-Harabasz index | Between-cluster versus within-cluster dispersion | Higher |
| Adjusted Rand index (ARI) | Agreement with reference labels, adjusted for chance | Higher (1 is perfect) |
| Explained variance ratio | Fraction of variance retained by PCA | Higher, balanced against compression |

For sample $i$, silhouette compares its average within-cluster distance $a(i)$ with its smallest average distance to another cluster $b(i)$:

$$
s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}
$$

Silhouette may favor compact, convex groups over irregular shapes. ARI requires reference labels and is only used for external evaluation when available; it is not a label-free metric. For noise-aware algorithms, report how noise points were treated and how many were excluded.

## Experimental Results

The following is a **standalone demonstration**, executed using scikit-learn 1.8.0 on two synthetic datasets of 400 observations each. It is not a claim about existing assignment outputs. All models were fitted without reference labels. The known number of generating groups was supplied to K-Means, GMM and agglomerative clustering for this controlled comparison; DBSCAN parameters were fixed in the example. No held-out performance claim is made.

| Dataset | K-Means ARI | Agglomerative ARI | GMM ARI | DBSCAN ARI |
|---|---:|---:|---:|---:|
| Gaussian blobs | 1.000 | 1.000 | 1.000 | 1.000 |
| Two moons | 0.489 | 0.482 | 0.489 | **0.995** |

```mermaid
xychart-beta
    title "Two moons - Adjusted Rand index"
    x-axis ["K-Means", "Hierarchical", "GMM", "DBSCAN"]
    y-axis "ARI" 0 --> 1
    bar [0.489, 0.482, 0.489, 0.995]
```

| Two moons | Clusters | Noise points | Silhouette |
|---|---:|---:|---:|
| K-Means | 2 | 0 | 0.496 |
| Agglomerative (Ward) | 2 | 0 | 0.441 |
| GMM | 2 | 0 | 0.496 |
| DBSCAN | 2 | 1 | 0.385 |

Silhouette excludes noise observations; ARI includes all observations, treating `-1` as a label. The Gaussian blobs experiment produced a silhouette score of 0.907 for all four methods.

**Key finding:** all methods recovered the separated Gaussian groups, but DBSCAN recovered the curved moon-shaped groups much more accurately. Despite that, its silhouette was lower. This illustrates why cluster geometry, noise coverage and multiple evaluation metrics matter more than optimizing a single score. These are results on particular synthetic datasets and parameter settings, not universal algorithm rankings.

## Choosing an Algorithm

```mermaid
flowchart TD
    A{What is the goal?} -->|Compression| B{Linear structure adequate?}
    B -->|Yes| C[PCA]
    B -->|No, visualization| D[t-SNE or UMAP]
    A -->|Find unusual observations| E[Isolation Forest]
    A -->|Find clusters| F{Expected structure?}
    F -->|Compact groups| G[K-Means]
    F -->|Nested groups| H[Hierarchical clustering]
    F -->|Irregular shapes and noise| I[DBSCAN]
    F -->|Overlapping probabilistic groups| J[GMM]
```

This is a starting guide, not a strict rule. Compare several candidates and validate the results against the problem context.

## Getting Started

```bash
python -m pip install numpy scipy scikit-learn matplotlib
# Optional, for UMAP:
python -m pip install umap-learn
```

<details>
<summary><b>Run the reproducible clustering benchmark</b></summary>

Copy this example into a Python script and run it. No external dataset is required.

```python
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

datasets = {
    "Gaussian blobs": make_blobs(
        n_samples=400, centers=3, cluster_std=0.6, random_state=42
    ),
    "Two moons": make_moons(
        n_samples=400, noise=0.05, random_state=42
    ),
}

for dataset_name, (X, y_reference) in datasets.items():
    X = StandardScaler().fit_transform(X)
    # Known design parameter for this controlled synthetic demonstration.
    k = 3 if dataset_name == "Gaussian blobs" else 2

    models = {
        "K-Means": KMeans(n_clusters=k, n_init=10, random_state=42),
        "Agglomerative": AgglomerativeClustering(n_clusters=k),
        "GMM": GaussianMixture(n_components=k, random_state=42),
        "DBSCAN": DBSCAN(eps=0.22, min_samples=5),
    }

    print(f"\n{dataset_name}")
    for name, model in models.items():
        labels = model.fit_predict(X)
        valid = labels != -1
        n_clusters = len(np.unique(labels[valid]))
        noise = int((~valid).sum())
        silhouette = (
            silhouette_score(X[valid], labels[valid])
            if 1 < n_clusters < valid.sum()
            else float("nan")
        )
        ari = adjusted_rand_score(y_reference, labels)
        print(f"{name:15} clusters={n_clusters} noise={noise} "
              f"silhouette={silhouette:.3f} ARI={ari:.3f}")
```

The reference labels are used only for external evaluation, never passed to `fit_predict`. Small numerical differences are possible across library versions.

</details>

## Key Takeaways

- Unsupervised learning discovers structure rather than predicting supplied labels.
- Feature representation and scaling can fundamentally change the discovered patterns.
- K-Means, DBSCAN, hierarchical clustering and GMM use different assumptions about clusters.
- PCA compresses features; t-SNE and UMAP are useful exploratory visualization methods.
- Internal metrics and visualizations must be complemented by stability checks and domain interpretation.
- An unsupervised result is a hypothesis about structure, not automatic proof of meaningful real-world groups.

---

[Repository](https://github.com/Mateos06/holbertonschool-machine_learning) · [Scikit-learn Clustering](https://scikit-learn.org/stable/modules/clustering.html) · [Dimensionality Reduction](https://scikit-learn.org/stable/modules/decomposition.html)
