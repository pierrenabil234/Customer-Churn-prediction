# Customer Churn Prediction

A scikit-learn workflow that predicts which customers will churn (`Churn = Yes`), so retention efforts can be targeted at the right people. Everything lives in a single notebook, `Churn.ipynb`.

## Highlights

- **Leakage-safe by design.** The train/test split happens first. Imputation, encoding, scaling and SMOTE are all fitted on training data only, inside one pipeline.
- **One reproducible pipeline.** A `ColumnTransformer` plus an `imblearn` `Pipeline` replace manual preprocessing, so cross-validation and grid search stay clean.
- **Imbalance handled correctly.** SMOTE is applied only to training folds, never to validation or test data.
- **Model comparison and interpretability.** A tuned Decision Tree is compared with Logistic Regression, followed by a feature-importance analysis.

## Dataset

The notebook expects a CSV named `customer_churn_data.csv` with these columns:

| Type | Columns |
|---|---|
| Identifier (dropped) | `CustomerID` |
| Numeric | `Age`, `Tenure`, `MonthlyCharges`, `TotalCharges` |
| Categorical | `Gender`, `ContractType`, `InternetService`, `TechSupport` |
| Target | `Churn` (`Yes` / `No`, mapped to 1 / 0) |

The dataset is not included in this repository. `InternetService` has roughly 30% missing values, which the pipeline imputes.

## Notebook Walkthrough

1. **Setup**: imports and a fixed random seed (`42`).
2. **Load and inspect**: shape, dtypes, missing values, duplicates, summary statistics.
3. **Exploratory data analysis**: churn distribution, charges and tenure by churn, churn rate by contract type, correlation matrix.
4. **Train/test split**: 80/20, stratified on `Churn`.
5. **Preprocessing pipeline**:
   - Categorical: most-frequent imputation, then one-hot encoding (`drop="first"`).
   - Numeric: median imputation, then standard scaling.
6. **Baseline**: untuned Decision Tree, 5-fold stratified cross-validation.
7. **Class imbalance**: the same tree with SMOTE inside the pipeline.
8. **Hyperparameter tuning**: `GridSearchCV` over `max_depth`, `min_samples_split`, `min_samples_leaf` and `criterion`, optimising F1.
9. **Held-out evaluation**: classification report, ROC AUC, PR AUC, confusion matrix and precision-recall curve.
10. **Comparison model**: Logistic Regression with SMOTE.
11. **Model comparison**: F1, ROC AUC and PR AUC side by side.
12. **Feature importance**: top 15 drivers from the tuned tree.
13. **Conclusion** and next steps.
=
## Suggested Next Steps

- Validate on a newer, out-of-time sample.
- Compare SMOTE with `class_weight="balanced"`.
- Try `KNNImputer` inside the categorical pipeline (keep it inside the pipeline to avoid leakage).
- Serialize the preprocessor and tuned model together with `joblib` so training and serving transforms cannot drift apart.
