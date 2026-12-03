# Customer Risk Status Classification

End-to-end machine learning project predicting customer **Risk Status** (`0` = Low Risk, `1` = High Risk) using customer demographics, transaction activity, and credit behavior features.

## Project Structure
- `notebooks/risk_classification.ipynb`: Complete workflow covering data prep, KNN imputation, baseline logistic regression, class imbalance handling, tree ensembles, hyperparameter tuning, and ROC/AUC evaluation.
- `part_a_theory.pdf`: Concise answers to Part A conceptual questions.
- `reports/final_report.md`: Model comparison, error analysis, and business recommendations.
- `figures/`: Confusion matrices, imbalance comparisons, and ROC curves.

## Key Workflow Highlights
1. **Preprocessing:** Stratified train-test split (`80/20`) and `KNNImputer` fit strictly on training data to prevent leakage.
2. **Imbalance Handling:** Evaluated baseline vs. Under-Sampling, Over-Sampling, SMOTE, and ADASYN using minority-class recall, F1-score, and AUC-ROC.
3. **Models & Tuning:** Compared Logistic Regression, Decision Tree, and Random Forest, optimizing hyperparameters with `RandomizedSearchCV` and `GridSearchCV`.
4. **Business Objective:** Prioritized minimizing **False Negatives (Type-II errors)** so high-risk customers are caught early.
