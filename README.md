cst600-week07-ensembles-chennipb
Project: Ensemble Learning for Breast Cancer Diagnosis

Author: Bharma teja chennipati
Course: CST600 – Advanced Machine Learning
Week: 7
Date: 12-12-2025

📌 Overview

This project explores ensemble learning methods—Bagging and Boosting—to improve diagnostic accuracy and model stability for breast cancer prediction.

We compare three models:

Decision Tree (baseline)

Bagging Classifier (50 trees)

Gradient Boosting Classifier

The goal is to examine how Bagging reduces variance and how Boosting reduces bias, and interpret their relevance in a clinical decision-support context.

📊 Dataset

Source: sklearn.datasets.load_breast_cancer()

Samples: 569

Features: 30 numerical features derived from digitized FNA images


Target classes:

0 — malignant

1 — benign


Preprocessing:

StandardScaler for numeric features

No missing data

Train/test split with stratify=y

This dataset is de-identified and suitable for academic ML use.


📁 Repository Structure
cst600-week07-ensembles-chennipb/
│
├── README.md
├── requirements.txt
├── figures/
│     ├── cm_tree.png
│     ├── cm_bag.png
│     ├── cm_gb.png
│     └── gb_staged.png
│
└── src/
      ├── main.py
      ├── data_load.py
      ├── preprocess.py
      ├── base_tree.py
      ├── bagging.py
      ├── boosting.py
      ├── evaluate.py
      └── utils.py

⚙ Environment Setup
1. Create virtual environment
python -m venv .venv

2. Activate the environment

Windows:

.venv\Scripts\activate


macOS / Linux:

source .venv/bin/activate

3. Install dependencies
pip install -r requirements.txt

▶ Running the Project

Run all training, evaluation, and plotting:

python src/main.py


This script will:

✓ Train Decision Tree, Bagging, and Gradient Boosting models
✓ Print metrics (Accuracy, Precision, Recall, F1)
✓ Generate confusion matrices
✓ Run 5-fold cross-validation for stability
✓ Save performance plots to figures/

📈 Results Summary
Decision Tree (Baseline)

Accuracy: ~0.92

F1 (macro): ~0.91

CV Mean F1: ~0.92

Higher variance → unstable predictions


Bagging (50 Trees)

Accuracy: ~0.94

F1 (macro): ~0.93

CV Mean F1: ~0.95

CV Std: Lower → more stable

Strong variance reduction


Gradient Boosting

Accuracy: ~0.96

F1 (macro): ~0.95

CV Mean F1: ~0.95

Best overall performance

Bias reduction → stronger generalization


🩺 Clinical Interpretation (High-Level)

Higher Recall reduces the likelihood of missing malignant tumors

Ensembles provide more consistent predictions, supporting safer diagnostic decisions

Boosting improves subtle pattern recognition

Bagging helps reduce instability found in single-tree models


🔍 Responsible Modeling Guardrails

Dataset is public and de-identified

No sensitive attributes included

No data leakage—preprocessing fit on training data only

Fixed random_state ensures reproducibility

Metrics beyond accuracy (precision/recall/F1) are prioritized due to clinical sensitivity