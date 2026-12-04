<div align="center">

# Linear Models & Kernel Methods

**Regression · Regularization · Classification · Explainable AI**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-7357D9?style=flat-square)

[Machine Learning](../README.md) · [Repository](../../README.md)

<img src="assets/models.svg" width="90%" alt="Linear models and decision boundaries">

</div>

## Overview

This module explores the mathematical foundations and practical implementation of **linear regression, regularized models, probabilistic classification, kernel methods and explainable AI** using Python and Scikit-learn.

Through seven implementations and controlled synthetic experiments, it demonstrates how model assumptions, regularization, feature relevance and decision boundaries influence predictive performance.

The main objective is not simply to train a model, but to understand **why it works, when it fails and how its predictions can be evaluated and explained**.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Generate synthetic data] --> B[Prepare features and target]
    B --> C[Separate training and evaluation data]
    C --> D{Problem type}
    D -->|Regression| E[OLS / Ridge / Lasso]
    D -->|Classification| F[Logistic Regression / SVM]
    E --> G[Fit regression model]
    F --> H[Fit classifier]
    G --> I[MSE / RMSE / MAE / R²]
    H --> J[Accuracy and decision boundaries]
    G --> K[SHAP explanations where applicable]
    H --> K
    I --> L[Interpret and compare results]
    J --> L
    K --> L
```

The diagram represents the general experimental workflow. Individual tasks focus on different parts of this process.

## Implementations

| Task | Implementation | Key concept | Objective |
|:---:|---|---|---|
| 0 | [Linear Regression](0-linear_regression.py) | Ordinary least squares | Predict continuous values |
| 1 | [Regression Metrics](1-regression_evaluation_metrics.py) | MSE, RMSE, MAE, R² | Evaluate regression performance |
| 2 | [Ridge Regression](2-ridge_regression.py) | L2 regularization | Reduce coefficient instability |
| 3 | [Lasso Regression](3-Lasso_regression.py) | L1 regularization | Encourage sparse coefficients |
| 4 | [SHAP](4-shap.py) | Feature contributions | Explain individual predictions |
| 5 | [Logistic Regression](5-logisitc_regression.py) | Sigmoid and probability | Perform binary classification |
| 6 | [Support Vector Machines](6-svm.py) | Linear, polynomial and RBF kernels | Learn linear and nonlinear boundaries |

## 1. Linear Regression

Linear regression models the relationship between input features and a continuous target as a weighted sum:

$$
\hat{y} = w_0 + \sum_{j=1}^{p} w_j x_j
$$

Ordinary least squares (OLS) estimates the coefficients by minimizing the sum of squared residuals:

$$
\min_{w_0,w}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

- **Advantages:** simple, interpretable and computationally efficient.
- **Limitations:** sensitive to outliers, correlated features and nonlinear relationships.
- **Use cases:** price estimation, demand forecasting and continuous-value prediction.

## 2. Regression Evaluation Metrics

Let $y_i$ be the observed value, $\hat{y}_i$ the prediction, and $\bar{y}$ the mean observed value.

| Metric | Formula | Interpretation |
|---|---|---|
| MSE | $\frac{1}{n}\sum (y_i-\hat{y}_i)^2$ | Penalizes large errors more heavily |
| RMSE | $\sqrt{\mathrm{MSE}}$ | Measures error in the original target units |
| MAE | $\frac{1}{n}\sum \lvert y_i-\hat{y}_i\rvert$ | Average absolute prediction error |
| R² | $1-\frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}$ | Improvement over predicting the target mean, relative to total variation |

Lower MSE, RMSE and MAE are better. Higher R² is generally better; R² can be negative on evaluation data when a model performs worse than the mean-prediction reference.

## 3. Regularization: Ridge & Lasso

Regularization adds a penalty to the training objective to discourage overly complex models and reduce sensitivity to the training data. The parameter $\alpha$ controls the strength of the penalty.

### Ridge Regression — L2

$$
\min_{w_0,w}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2+\alpha\sum_{j=1}^{p}w_j^2
$$

Ridge shrinks coefficients toward zero without generally making them exactly zero. It is especially useful when features are highly correlated (**multicollinearity**), because OLS coefficients may otherwise be unstable.

### Lasso Regression — L1

$$
\min_{w_0,w}\left[\frac{1}{2n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2+\alpha\sum_{j=1}^{p}|w_j|\right]
$$

Lasso can set some coefficients exactly to zero, effectively performing **embedded feature selection**. It is useful when many input features are irrelevant, although correlated useful features may be selected inconsistently.

The objective normalizations above follow Scikit-learn's Ridge and Lasso conventions. Their alpha values are not directly interchangeable. Feature scaling is important when comparing coefficient penalties across features with different units.

```mermaid
flowchart LR
    A[Linear regression] --> B[OLS]
    A --> C[Ridge - L2]
    A --> D[Lasso - L1]
    B --> E[No coefficient penalty]
    C --> F[Shrinks coefficients]
    D --> G[Can zero coefficients]
    E --> H[Simple baseline]
    F --> I[Greater stability]
    G --> J[Sparse model]
```

| Property | OLS | Ridge | Lasso |
|---|---|---|---|
| Penalty | None | Squared coefficients | Absolute coefficients |
| Coefficient shrinkage | No | Yes | Yes |
| Embedded feature selection | No | Generally no | Yes |
| Typical use | Baseline regression | Correlated features | Many irrelevant features |

## 4. Explainable AI with SHAP

SHAP (**SHapley Additive exPlanations**) uses ideas from cooperative game theory to estimate how individual features contribute to a model prediction relative to a reference value.

$$
f(x)=\phi_0+\sum_{j=1}^{p}\phi_j
$$

Here, $\phi_0$ is the baseline output and $\phi_j$ is the contribution attributed to feature $j$ on the explainer's output scale.

```mermaid
flowchart LR
    A[Trained model] --> C[SHAP explainer]
    B[Input observation and reference data] --> C
    C --> D[Feature contributions]
    D --> E[Local prediction explanation]
    D --> F[Global feature importance]
```

Positive SHAP values increase the explained output relative to the baseline, while negative values decrease it. Aggregating absolute SHAP values across observations can help identify globally influential features. SHAP explains model behavior; it does not prove that a feature causes the real-world outcome.

## 5. Logistic Regression

Despite its name, logistic regression is a **classification algorithm**. It transforms a linear score into a probability through the sigmoid function:

$$
z=w_0+w^Tx
$$

$$
P(y=1\mid x)=\frac{1}{1+e^{-z}}
$$

```mermaid
flowchart LR
    A[Input features] --> B[Linear score]
    B --> C[Sigmoid function]
    C --> D[Class 1 probability]
    D --> E{Probability at least 0.5?}
    E -->|Yes| F[Class 1]
    E -->|No| G[Class 0]
```

The threshold of 0.5 is a common default for binary classification, but it can be adjusted according to the cost of false positives and false negatives. Logistic regression is interpretable and efficient, but produces a linear decision boundary in the original feature space unless nonlinear features are introduced.

## 6. Support Vector Machines & Kernels

Support Vector Machines (SVMs) learn a decision boundary that seeks to maximize the margin between classes while allowing violations through a soft-margin penalty.

**Support vectors** are the influential training observations that determine the boundary. Kernels allow an SVM to learn nonlinear relationships without explicitly computing all transformed features.

| Kernel | Mathematical form | Typical application |
|---|---|---|
| Linear | $K(x,z)=x^Tz$ | Approximately linearly separable data |
| Polynomial | $K(x,z)=(\gamma x^Tz+r)^d$ | Polynomial feature interactions |
| RBF | $K(x,z)=\exp(-\gamma\lVert x-z\rVert^2)$ | Complex nonlinear decision boundaries |

```mermaid
flowchart TD
    A[Classification problem] --> B{Boundary complexity}
    B -->|Approximately linear| C[Linear kernel]
    B -->|Polynomial interactions| D[Polynomial kernel]
    B -->|Complex nonlinear structure| E[RBF kernel]
    C --> F[Validate candidate models]
    D --> F
    E --> F
    F --> G[Choose kernel and hyperparameters]
```

Important hyperparameters include `C`, which controls the trade-off between margin and training violations; `gamma`, which controls the influence range of individual samples for RBF; and `degree`, which controls polynomial complexity. Kernel choice and hyperparameters should be validated rather than selected from test performance.

## Experimental Results

### Baseline regression performance

| Metric | OLS result |
|---|---:|
| MSE | 24.5471 |
| RMSE | 4.9545 |
| MAE | 3.6775 |
| R² | 0.8266 |

### Regularization experiments

| Experiment | OLS baseline (R²) | Regularized model (R²) | Improvement |
|---|---:|---:|---:|
| Multicollinearity | 0.8266 | Ridge: **0.8310** | +0.0044 |
| Feature selection | 0.4885 | Lasso: **0.8185** | +0.3300 |

```mermaid
xychart-beta
    title "Regularization experiments — R²"
    x-axis ["OLS (Ridge exp.)", "Ridge", "OLS (Lasso exp.)", "Lasso"]
    y-axis "R²" 0 --> 1
    bar [0.8266, 0.8310, 0.4885, 0.8185]
```

Ridge produces a modest R² improvement in the multicollinearity experiment. Its principal motivation is coefficient stability, which cannot be established from R² alone. Lasso substantially improves R² in the separate feature-selection experiment, setting **44 of 50 coefficients to zero**.

```mermaid
pie showData
    title Lasso coefficient sparsity
    "Zero coefficients" : 44
    "Nonzero coefficients" : 6
```

The resulting model retains 12% of the original feature coefficients. Sparsity is not, by itself, proof that every excluded feature is irrelevant.

### Classification performance

Logistic regression achieved **88% accuracy** in its separate binary classification experiment.

The concentric-class experiment evaluates how different classifiers handle nonlinear class separation:

| Model | Accuracy |
|---|---:|
| Logistic Regression | 27% |
| Linear SVM | 37% |
| Polynomial SVM | 45% |
| RBF SVM | **95%** |

```mermaid
xychart-beta
    title "Concentric-class classification accuracy"
    x-axis ["Logistic", "Linear SVM", "Poly SVM", "RBF SVM"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [27, 37, 45, 95]
```

The RBF kernel achieved the highest accuracy in this experiment because its flexible nonlinear boundary is well suited to concentric class structures. The 88% logistic regression result above belongs to a different experiment and should not be compared directly with these results.

> All reported results come from the supplied synthetic experiments. They illustrate model behavior under specific conditions and are not general performance guarantees. Reliable comparisons require consistent evaluation splits and appropriate validation.

## Key Takeaways

- OLS provides a simple and interpretable regression baseline.
- Ridge addresses coefficient instability caused by correlated features.
- Lasso encourages sparsity and can perform feature selection.
- Logistic regression estimates class probabilities with a linear decision boundary.
- SVM kernels extend classification to nonlinear patterns.
- SHAP makes model predictions more interpretable at the feature level.
- Model evaluation must account for the dataset, assumptions and validation strategy.

## Getting Started

### Install dependencies

```bash
python -m pip install numpy scikit-learn matplotlib shap
```

### Run the experiments

Place the original assignment's `N-main.py` test scripts in this directory, then execute the corresponding script. For example:

```bash
python 3-main.py
```

Synthetic datasets are generated inside the test scripts; no external dataset is required. Model constructors return unfitted estimators, with training and evaluation handled separately.

---

<div align="center">

[Machine Learning](../README.md) · [Tree Models](../tree_models/README.md) · [Repository](../../README.md)

</div>
