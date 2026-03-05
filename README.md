# Stochastic Gradient Descent from Scratch

A from-scratch implementation of **Stochastic Gradient Descent (SGD)** with **L2-regularized Logistic Regression**, applied to the [UCI Adult (a9a) dataset](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#a9a). The project explores how key hyperparameters — learning rate, regularization strength, and number of training epochs — affect convergence and generalization.

---

## Table of Contents

- [Overview](#overview
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Algorithm](#algorithm)
  - [Logistic Regression](#logistic-regression)
  - [SGD Update Rule](#sgd-update-rule)
  - [Loss Function](#loss-function)
- [Hyperparameter Experiments](#hyperparameter-experiments)
  - [Experiment 1: Learning Rate](#experiment-1-learning-rate)
  - [Experiment 2: L2 Regularization](#experiment-2-l2-regularization)
  - [Experiment 3: Number of Epochs](#experiment-3-number-of-epochs)
- [Results](#results)
- [Getting Started](#getting-started)
  - [Requirements](#requirements)
  - [Running the Notebook](#running-the-notebook)

---

## Overview

This project implements binary classification using logistic regression optimized with stochastic gradient descent, built entirely with NumPy (no machine-learning libraries). The goal is to:

1. Understand the mechanics of SGD by coding it from scratch.
2. Evaluate the model on the Adult dataset (predicting whether income exceeds $50K/yr).
3. Investigate how hyperparameters influence training loss, training error, and validation error.

---

## Repository Structure

```
Stochastic-Gradient-Descent/
├── SDG_from_scratch.ipynb   # Main Jupyter notebook with implementation and experiments
└── README.md
```

> **Note:** The dataset files (`a9a.train.txt` and `a9a.test.txt`) are in LIBSVM format and must be downloaded separately (see [Getting Started](#getting-started)).

---

## Dataset

The [Adult (a9a) dataset](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#a9a) from the LIBSVM repository is a binary classification task:

| Split      | Samples | Features |
|------------|---------|----------|
| Training   | 32,561  | 123      |
| Validation | 16,281  | 123      |

Labels are mapped from `{-1, +1}` to `{0, 1}` to suit the logistic regression formulation.  
A bias term is appended to every feature vector, making the effective dimensionality **124**.

---

## Algorithm

### Logistic Regression

Given a weight vector **w** ∈ ℝ¹²⁴ and an input **x** ∈ ℝ¹²⁴, the predicted probability is:

```
p = sigmoid(w · x)   where   sigmoid(z) = 1 / (1 + exp(-z))
```

The predicted class is `1` if `p ≥ 0.5`, else `0`.

### SGD Update Rule

At each iteration a single training example `(xᵢ, yᵢ)` is drawn at random and the weights are updated:

```
gradient_weights = (p - y) * xᵢ[:-1]  +  l2 * w[1:]   # L2 regularization on weights
gradient_bias    = (p - y)                               # No regularization on bias

w  ←  w  −  lr * gradient
```

### Loss Function

The objective is the **binary cross-entropy loss** with L2 regularization:

```
L(w) = -mean[ y·log(p) + (1-y)·log(1-p) ]  +  (l2/2) * ||w[1:]||²
```

Metrics are logged once per epoch (every 32,561 iterations).

---

## Hyperparameter Experiments

### Experiment 1: Learning Rate

**Baseline:** `lr = 0.001`  
**Tested values:** `[0.0001, 0.0005, 0.001, 0.01, 0.05]`

| Learning Rate | Behavior |
|---|---|
| 0.0001, 0.0005 | Steady but slow convergence; stable validation error |
| 0.001 | Faster convergence; slight instability in later epochs |
| 0.01, 0.05 | Fast initial convergence but increasing instability; `lr=0.05` shows divergence |

**Conclusion:** A moderate learning rate (0.001) balances speed and stability. Very high rates risk divergence; very low rates converge too slowly.

---

### Experiment 2: L2 Regularization

**Baseline:** `l2 = 0.0001`  
**Tested values:** `[0.0, 0.00001, 0.0001, 0.001, 0.01]`

| L2 Value | Behavior |
|---|---|
| 0.0, 1e-5 | Minimal overfitting; training and validation errors closely aligned |
| 0.0001, 0.001 | Optimal balance; stable generalization |
| 0.01 | Over-regularization; slow convergence and lower overall accuracy |

**Conclusion:** Moderate regularization (`l2 = 0.0001`–`0.001`) prevents overfitting without sacrificing model capacity.

---

### Experiment 3: Number of Epochs

**Baseline:** 10 epochs (325,610 iterations)  
**Tested values:** `[1, 5, 10, 15, 20]` epochs

| Epochs | Behavior |
|---|---|
| 1 | Insufficient convergence; high training and validation error |
| 5–10 | Rapid error reduction; errors stabilize |
| 15–20 | Errors plateau; minimal further improvement; no significant overfitting |

**Conclusion:** Most learning occurs within the first 10 epochs. Additional epochs yield diminishing returns rather than overfitting, likely due to regularization.

---

## Results

Using the default hyperparameters (`lr = 0.001`, `l2 = 0.0001`, `T = 325,610` iterations / 10 epochs):

| Metric | Value |
|---|---|
| Final Training Error | ~15.31% |
| Final Validation Error | ~14.89% |

---

## Getting Started

### Requirements

- Python 3.7+
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)
- [Jupyter Notebook](https://jupyter.org/) or [JupyterLab](https://jupyterlab.readthedocs.io/)

Install dependencies:

```bash
pip install numpy matplotlib jupyter
```

### Running the Notebook

1. **Download the dataset** in LIBSVM format from the [LIBSVM datasets page](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#a9a) and place both files in the repository root:
   - `a9a.train.txt`
   - `a9a.test.txt`

2. **Launch Jupyter:**

   ```bash
   jupyter notebook SDG_from_scratch.ipynb
   ```

3. **Run all cells** sequentially. The notebook is organized into the following parts:
   - **Part 2** – Data loading and preprocessing
   - **Part 3** – Core functions: `sigmoid`, `logreg_loss`, `logreg_error`, `logreg_sgd`
   - **Part 4** – Training baseline model and plotting loss/error curves
   - **Part 5** – Hyperparameter experiments (learning rate, L2 regularization, epochs)

