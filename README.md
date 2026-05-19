# PDAN8411 Part 2
## Breast Cancer Classification

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![matplotlib](https://img.shields.io/badge/Matplotlib-Visualisation-11557C?style=for-the-badge)](https://matplotlib.org/)
[![seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-4C72B0?style=for-the-badge)](https://seaborn.pydata.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)](./)
[![Academic](https://img.shields.io/badge/Academic-PDAN8411-blueviolet?style=for-the-badge)](./)

## Project Summary

A compact, well-documented machine learning workflow for breast cancer classification, built for the PDAN8411 Portfolio of Evidence.

This repository is designed to be easy to navigate, visually polished, and academically clear. It combines code, visuals, and a formal report so the full analytical story can be understood at a glance.

The project presents a complete end-to-end **binary classification** analysis focused on identifying **malignant vs benign breast tumours** from digitised biopsy measurements.

The analysis was developed as a proof-of-concept for a South African medical aid scheme that wants to accelerate the processing of **dreaded disease benefits** for cancer-related claims. The analysis uses the **Breast Cancer Wisconsin (Diagnostic)** dataset and follows a structured machine learning workflow covering dataset justification, exploratory data analysis, feature selection, model training, model evaluation, and an advanced preprocessing pipeline.

## Table of Contents

- [Project Summary](#project-summary)
- [Business Objective](#business-objective)
- [Repository Structure](#repository-structure)
- [Notebook Workflow](#notebook-workflow)
- [Models Included](#models-included)
- [Advanced Pipeline](#advanced-pipeline)
- [Graphs and What They Show](#graphs-and-what-they-show)
- [Key Findings](#key-findings)
- [Deliverables](#deliverables)
- [How to Run the Notebook](#how-to-run-the-notebook)
- [Academic Context](#academic-context)
- [Author](#author)

## Business Objective

The aim of the project is to build a classification model that can help flag likely **malignant** cases as early as possible. In the business context, this supports:

- Faster screening of cancer-related benefit applications.
- Reduced risk of missing genuine malignant cases.
- More consistent and data-informed prioritisation.
- A foundation for a future production model trained on South African clinical data.

Because the cost of missing a malignant case is much higher than incorrectly flagging a benign case, the project places strong emphasis on **Recall**, while also reporting Accuracy, Precision, F1-Score, ROC-AUC, confusion matrices, ROC curves, and calibration diagnostics.

## Repository Structure

```text
PDAN8411_PART2_CLASSIFICATION/
├── data/
│   └── breast_cancer_wisconsin.csv
├── PDAN8411_Part2_Classification.ipynb
├── figure_01_class_distribution.png
├── figure_02_grouped_means_heatmap.png
├── figure_03_mean_feature_histograms.png
├── figure_04_boxplots_mean_features.png
├── figure_05_violin_plots_top6.png
├── figure_06_swarm_plots_top4.png
├── figure_07_correlation_heatmap_all30.png
├── figure_08_correlation_heatmap_mean.png
├── figure_09_pairplot_top5.png
├── figure_10_pointbiserial_correlation.png
├── figure_11_outlier_counts.png
├── figure_12_malignant_benign_ratio.png
├── figure_13_shapiro_wilk_normality.png
├── figure_14_eda_summary_dashboard.png
├── figure_15_mean_vs_worst_feature_comparison.png
├── figure_16_se_features_boxplots.png
├── figure_17_cumulative_feature_importance.png
├── figure_18_feature_importance_ranking.png
├── figure_18b_calibration_curves.png
├── figure_19_selected_vs_dropped_features.png
├── figure_20_gridsearchcv_heatmap.png
├── figure_21_calibration_curves.png
├── figure_21_confusion_matrices.png
├── figure_22_confusion_matrices.png
├── figure_22_roc_curves.png
├── figure_23_precision_recall_curves.png
├── figure_23_roc_curves.png
├── figure_24_metrics_comparison.png
├── figure_24_precision_recall_curves.png
├── figure_25_final_model_feature_importance.png
├── figure_25_metrics_comparison.png
├── figure_26_final_model_feature_importance.png
└── Cameron Chetty - PDAN8411 - POE - PART 2 - REPORT Q6.pdf
```

## Notebook Workflow

The Jupyter notebook is structured as a full analytical pipeline rather than only a model training script.

### 1. Dataset justification
- Confirms suitability of the dataset for binary classification.
- Reviews data quality, class structure, variable types, and practical relevance to the medical aid use case.
- Motivates why breast tumour classification is an appropriate proof-of-concept for benefit screening.

### 2. Algorithm justification
- Compares model suitability for the problem.
- Positions **Random Forest** as the primary classifier because it handles non-linearity, feature interactions, outliers, and correlated predictors well.
- Uses **Logistic Regression** as a linear baseline for comparison.

### 3. Exploratory Data Analysis (EDA)
- Examines class balance, central tendency, spread, skewness, outliers, correlation, class separation, and statistical assumptions.
- Connects statistical findings directly to model design decisions.
- Demonstrates how tumour size, irregularity, and worst-case measurements differ between malignant and benign cases.

### 4. Feature engineering and selection
- Uses model-based feature importance to reduce the original feature space.
- Retains the most informative predictors while removing low-signal variables.
- Confirms that a relatively small subset of features carries most of the predictive signal.

### 5. Model training
The notebook trains and compares multiple model variants:

- **Model 1:** Logistic Regression baseline.
- **Model 2:** Original Random Forest.
- **Model 3:** Tuned Random Forest using `GridSearchCV` and 5-fold stratified cross-validation.
- **Model 4:** Advanced preprocessing pipeline integrating robust scaling, class balancing, feature selection, and calibrated probabilities.

### 6. Model evaluation
The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion matrices
- ROC curves
- Precision-Recall curves
- Calibration curves
- Feature importance interpretation
- Overfitting / underfitting diagnosis using training vs test performance

## Models Included

| Model | Purpose | Notes |
|---|---|---|
| Logistic Regression | Baseline linear classifier | Measures how much can be achieved with a simpler linear boundary |
| Random Forest (Original) | Untuned ensemble benchmark | Strong non-linear classifier with default settings |
| Random Forest (Tuned) | Final selected conventional model | Tuned with `GridSearchCV` using ROC-AUC |
| Advanced Pipeline | Research-enhanced workflow | Adds robust preprocessing, leakage-safe sequencing, class balancing, and calibrated outputs |

## Advanced Pipeline

One of the strongest parts of the notebook is the inclusion of an **Advanced Preprocessing Pipeline**, designed to go beyond the standard classroom workflow.

The pipeline integrates:

- **RobustScaler** to reduce the influence of extreme values.
- **SMOTE** to address the mild class imbalance safely within the training workflow.
- **Model-based feature selection** to keep only the most informative predictors.
- **Calibrated Random Forest probabilities** to improve the reliability of predicted malignancy scores.
- **Leakage-safe sequencing** using a formal pipeline object so preprocessing is applied consistently during fitting, validation, and prediction.

This makes the project more reproducible, more deployment-aware, and more aligned with best practice for real-world machine learning.

## Graphs and What They Show

Below is a summary of the major figures included in the notebook.

### EDA figures

These charts document the raw data structure, class balance, distribution shape, feature overlap, and statistical relationships that informed later preprocessing and model choices.

| Figure | Focus | Summary |
|---|---|---|
| Figure 1 | Class distribution | Shows the balance between Benign and Malignant cases and motivates stratified splitting and recall-focused evaluation. |
| Figure 2 | Grouped means heatmap | Compares average feature values across diagnosis groups to highlight broad class differences. |
| Figure 3 | Mean feature histograms | Shows the distributions of mean tumour features and helps identify skewness and separation. |
| Figure 4 | Boxplots of mean features | Highlights median differences, spread, and potential outliers by feature. |
| Figure 5 | Violin plots of top features | Visualises class separation and density shape for the most discriminating variables. |
| Figure 6 | Swarm plots | Shows individual observations and overlap between malignant and benign cases. |
| Figure 7 | Correlation heatmap (all 30 features) | Reveals the overall correlation structure and groups of strongly related measurements. |
| Figure 8 | Correlation heatmap (mean features only) | Provides a more readable view of the strongest pairwise relationships among mean measurements. |
| Figure 9 | Pairplot of top 5 mean features | Shows two-dimensional class separation and confirms that malignant cases cluster differently from benign cases. |
| Figure 10 | Point-biserial correlation | Measures the strength and direction of each feature's relationship with the diagnosis label. |
| Figure 11 | Outlier counts using IQR | Identifies which features contain the most extreme observations, especially among SE and worst measurements. |
| Figure 12 | Malignant vs benign ratio plot | Quantifies which features differ most strongly across the two diagnosis groups. |
| Figure 13 | Shapiro-Wilk normality results | Confirms that many features are non-normal, supporting the use of flexible non-parametric models. |
| Figure 14 | EDA summary dashboard | Consolidates the main EDA findings into a single high-level visual summary. |
| Figure 15 | Mean vs worst feature comparison | Shows that worst-case measurements often amplify malignant-benign separation. |
| Figure 16 | SE feature boxplots | Demonstrates that standard error features still carry useful signal despite being noisier. |

### Feature selection figures

These plots show how the feature space was reduced to the most informative variables while preserving the strongest diagnostic signal.

| Figure | Focus | Summary |
|---|---|---|
| Figure 17 | Cumulative feature importance | Shows how quickly predictive signal accumulates across the ranked features. |
| Figure 18 | Feature importance ranking | Displays the most influential features before final model consolidation. |
| Figure 19 | Selected vs dropped features | Clearly distinguishes which variables were retained and which were removed. |

### Training and tuning figures

These figures document how the models were fitted, compared, and improved through hyperparameter tuning and probability calibration.

| Figure | Focus | Summary |
|---|---|---|
| Figure 20 | GridSearchCV heatmap | Visualises how Random Forest performance changes across hyperparameter combinations. |
| Figure 18B / 21 | Calibration curves | Assesses how well predicted probabilities align with actual malignant rates. |

### Evaluation figures

These charts provide the final performance and interpretability view for the trained models.

| Figure | Focus | Summary |
|---|---|---|
| Figure 21 / 22 | Confusion matrices | Breaks down true positives, false positives, true negatives, and false negatives for the trained models. |
| Figure 22 / 23 | ROC curves | Compares ranking ability across all decision thresholds. |
| Figure 23 / 24 | Precision-Recall curves | Evaluates positive-class performance more directly for the malignant class. |
| Figure 24 / 25 | Metrics comparison | Summarises model performance side by side across key metrics. |
| Figure 25 / 26 | Final model feature importance | Interprets which tumour characteristics most strongly influence the final model predictions. |

> **Note:** Some figure numbers may appear in more than one output file because the notebook includes iterative refinements and updated versions of model diagnostics.

## Key Findings

- The dataset is high quality, fully numeric after preparation, and well suited to binary classification.
- Malignant tumours are consistently associated with larger, more irregular, and more concave nuclei.
- Worst-case measurements carry especially strong diagnostic signal.
- Several features are highly correlated, especially radius, perimeter, and area measurements.
- Random Forest outperforms the linear baseline on the clinically important malignant-class detection task.
- Hyperparameter tuning improves model quality further.
- The advanced pipeline makes the workflow more robust, reproducible, and deployment-ready.

## Deliverables

This repository includes the following main deliverables:

| Item | Description |
|---|---|
| Notebook | Full Jupyter analysis with code, markdown, and outputs. |
| Dataset | Breast cancer diagnostic CSV used for modelling. |
| Figures | Exported visuals from EDA, training, tuning, and evaluation. |
| Report | Formal PDF report submitted with the notebook. |

## How to Run the Notebook

1. Clone the repository.
2. Open the project in Jupyter Notebook or JupyterLab.
3. Ensure the required libraries are installed, including `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `imbalanced-learn`.
4. Run the notebook cells in order from top to bottom.
5. Review the exported figures and final report for the complete written interpretation.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn jupyter
```

## Academic Context

This project was completed as part of the **PDAN8411 - Programming for Data Analytics 1** Portfolio of Evidence. The work demonstrates:

- dataset justification,
- thorough EDA,
- feature selection,
- multi-model classification,
- hyperparameter tuning,
- advanced preprocessing pipelines,
- model evaluation and interpretation,
- business-focused analytical reporting.

## Author

**Cameron Chetty**  
PDAN8411 - Programming for Data Analytics 1  
Part 2 - Classification and Model Improvement

---

If this repository is being reviewed for academic moderation, the notebook and PDF report should be read together for the full technical discussion, business interpretation, and conclusion.
