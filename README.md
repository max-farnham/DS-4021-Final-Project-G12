# DS 4021 Final Project - Group 12

**Project Goal:** Evaluate whether machine learning models trained only on self-reported survey data from the CDC 2015 BRFSS dataset (without lab measurements) can accurately identify U.S. adults with diabetes.

**Group Members:** Max Farnham, Luke Brockenberry, Andy Xie

## Repository Contents

### Section 1: Software and Platform

* **Environment:** Google Colab / Jupyter Notebooks
* **Operating System:** Linux (Google Colab: `Linux-6.6.159+-x86_64-with-glibc2.39`) *(add macOS/Windows if teammates ran locally)*
* **Python Version:** 3.13.18 *(update/add versions if teammates used a different Python version)*
* **Packages:**
  * `pandas` (2.2.3)
  * `numpy` (2.4.6)
  * `scikit-learn` (1.6.1)
  * `lightgbm` (4.6.0)
  * `matplotlib` *(TBD - add version)*
  * `seaborn` *(TBD - add version)*
  * `torch` / PyTorch *(TBD - add version from Assignment 3)*

### Section 2: Map of Documentation

```text
DS-4021-Final-Project-G12/
├── README.md                                  # Project overview, environment, file map, and responsibilities
├── final_report.pdf                           # [TBD] 1-2 page final summary report
├── Data/
│   ├── dev_set.csv                            # 80% stratified training/development set (202,944 rows)
│   ├── reporting_set.csv                      # 20% held-out reporting set (50,736 rows)
│   ├── training_set_drive_link                # Google Drive backup link for training set
│   └── reporting_set_drive_link               # Google Drive backup link for reporting set
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb             # [TBD] Exploratory visualizations and summary statistics
│   ├── lbrocken_individual_ensembles.ipynb    # Individual modeling notebook - Luke (Assignment 2)
│   ├── [TBD_andy_notebook.ipynb]              # Individual modeling notebook - Andy (Assignment 1)
│   ├── [TBD_max_notebook.ipynb]               # Individual modeling notebook - Max (Assignment 3)
│   └── final_evaluation.ipynb                 # [TBD] Final model training on dev_set & evaluation on reporting_set
└── OUTPUT/                                    # [TBD] Saved figures/tables (optional if inline in notebooks)
```

### Section 3: Group Member Responsibilities

All individual models are trained and tuned strictly on `dev_set.csv` using 5-fold Stratified CV (`random_state=42`) with PR-AUC (`average_precision`) as our main comparison metric. `reporting_set.csv` is held out strictly for the final evaluation notebook.

| Group Member | Assignment | Assigned Modeling Task | Individual Notebook |
| :--- | :--- | :--- | :--- |
| Andy Xie | Assignment 1 | Penalized Logistic Regression (Ridge, Lasso, or ElasticNet) & Support Vector Machine (SVM) | *[TBD - add filename]* |
| Luke Brockenberry | Assignment 2 | Two Ensemble Methods: Random Forest (Bagging) & LightGBM (Boosting) | `NOTEBOOKS/lbrocken_individual_ensembles.ipynb` |
| Max Farnham | Assignment 3 | Neural Network implemented and trained in PyTorch | *[TBD - add filename]* |
