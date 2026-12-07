# DS 4021 Final Project - Group 12

**Project Goal:** Evaluate whether machine learning models trained only on self-reported survey data from the CDC 2015 BRFSS dataset (without lab measurements) can accurately identify U.S. adults who have diabetes.

**Group Members:** Luke Brockenberry, Max Farnham, Andy Xie

## Repository Contents
This repository contains the data, notebooks, outputs, and report for our DS 4021 final project. The `Data` folder holds the training and reporting sets, the `NOTEBOOKS` folder holds the descriptive analysis, the three individual modeling notebooks, and the final reporting-set evaluation, the `OUTPUT` folder holds saved tables and figures, and `final_report.pdf` summarizes the results.

### Section 1: Software and Platform

* **Environment:** Google Colab / Jupyter Notebooks
* **Operating System:** Linux (Google Colab: `Linux-6.6.159+-x86_64-with-glibc2.39`)
* **Python Version:** 3.13.18
* **Packages:**
  * `pandas` (2.2.3)
  * `numpy` (2.4.6)
  * `scikit-learn` (1.6.1)
  * `lightgbm` (4.6.0)
  * `matplotlib` (3.10.0)
  * `seaborn` (0.13.2)
  * `torch` / `PyTorch` (2.14.1)
* **Notes:**
  * The individual notebooks were run in separate Colab sessions. Andy's notebook ran on Python 3.12.16 with scikit-learn 1.8.0, NumPy 2.3.5, and matplotlib 3.10.8.
  * The descriptive analysis, final evaluation, and neural network notebooks load the data from this repository's raw GitHub URL and fall back to a local `Data/` folder. Luke's notebook expects `dev_set.csv` in its working directory, so copy it from `Data/` before running it.

### Section 2: Map of Documentation

```text
DS-4021-Final-Project-G12/
├── README.md                                  # Project overview, environment, file map, and responsibilities
├── final_report.pdf                           # 1-2 page final summary report
├── Data/
│   ├── dev_set.csv                            # 80% stratified training/development set (202,944 rows)
│   ├── reporting_set.csv                      # 20% held-out reporting set (50,736 rows)
│   ├── training_set_drive_link                # Google Drive backup link for training set
│   └── reporting_set_drive_link               # Google Drive backup link for reporting set
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb             # Exploratory visualizations and summary statistics
│   ├── lbrocken_individual_ensembles.ipynb    # Individual modeling notebook - Luke (Assignment 2)
│   ├── enzhexie_individual_logistic_svm.ipynb # Individual modeling notebook - Andy (Assignment 1)
│   ├── maxfarnham_individual_nn.ipynb         # Individual modeling notebook - Max (Assignment 3)
│   └── final_evaluation.ipynb                 # Final model training on dev_set & evaluation on reporting_set
├── OUTPUT/
    │   └── nn_cv_results.csv                  # Cross-validation results of the neural network (all 8 configurations)
```

### Section 3: Group Member Responsibilities

All individual models are trained and tuned strictly on `dev_set.csv` using 5-fold Stratified CV (`random_state=42`) with PR-AUC (`average_precision`) as our main comparison metric. `reporting_set.csv` is held out strictly for the final evaluation notebook.

| Group Member | Assignment | Assigned Modeling Task | Individual Notebook |
| :--- | :--- | :--- | :--- |
| Andy Xie | Assignment 1 | Ridge Logistic Regression & Linear Support Vector Machine (SVM) | `NOTEBOOKS/enzhexie_individual_logistic_svm.ipynb` |
| Luke Brockenberry | Assignment 2 | Two Ensemble Methods: Random Forest (Bagging) & LightGBM (Boosting) | `NOTEBOOKS/lbrocken_individual_ensembles.ipynb` |
| Max Farnham | Assignment 3 | Neural Network implemented and trained in PyTorch | `NOTEBOOKS/maxfarnham_individual_nn.ipynb` |

**Note on Target Label Definition:** The Kaggle documentation for `diabetes_binary_health_indicators_BRFSS2015.csv` describes class `1` as combining prediabetes and diabetes, so that label phrasing appears in our prerequisite document, the Assignment 1 and Assignment 3 notebooks (left unmodified to match Canvas submissions), and plot/text labels in the group notebooks. Cross-checking class counts against the 3-class BRFSS file (213,703 no diabetes, 4,631 prediabetes, 35,346 diabetes) confirmed that class `1` actually contains diabetes only (35,346 rows, 13.93%), with prediabetes folded into class `0` (218,334 rows, 86.07%). This affects label phrasing only—not any data splits, models, or metrics—and `final_report.pdf` and the Assignment 2 notebook use this verified definition.
