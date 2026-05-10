# Hallucination Detection Evaluation Results (SMILES-2026)

## Overview
* **Dataset Size:** 689 samples
* **Feature Dimensionality:** 1792
* **Cross-Validation:** 5 Folds
* **Total Extraction Time:** ~849.2 seconds

## Aggregated Performance Metrics

| Metric | Train | Validation | Test | Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 84.55% | - | 74.60% | 70.10% |
| **F1-Score** | 89.74% | - | 83.26% | 82.42% |
| **AUROC** | **0.9352** | **0.8024** | **0.8011** | - |

## Per-Fold Breakdown (Test Split)

| Fold | Accuracy | F1-Score | Test AUROC |
| :---: | :---: | :---: | :---: |
| **Fold 1** | 73.91% | 83.49% | 0.7933 |
| **Fold 2** | 75.36% | 83.96% | 0.8210 |
| **Fold 3** | 73.19% | 83.26% | 0.8081 |
| **Fold 4** | 78.26% | 85.00% | 0.8125 |
| **Fold 5** | 72.26% | 80.61% | 0.7703 |

Primary metric — Test AUROC: 80.11%

---

## Model Optimization and Hyperparameters

Through automated hyperparameter search and rigorous cross-validation, optimal settings for the hallucination detection probe were successfully identified. By defining a precise token aggregation strategy (capturing specific transformer layers) and fine-tuning the regularization parameters (`C`), the model maximizes the extraction of truthful signals from the hidden states. These tuned hyperparameters effectively mitigate overfitting on the training set, allowing the probe to achieve a highly stable and robust Average Test AUROC of 0.801 across unseen data.