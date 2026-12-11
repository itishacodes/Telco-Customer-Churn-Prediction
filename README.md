# Telco Customer Churn Prediction

A Logistic Regression classifier that predicts whether a telecommunications customer is likely to churn, using demographic information, account details, and service usage. The aim is to help a company identify at-risk customers and target them with retention strategies.

## Objective

Build and evaluate a binary classification model for customer churn, and identify the factors most associated with customers leaving.

## Dataset

- **Source:** [Kaggle: Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Target variable:** `Churn` (Yes/No)
- **Feature types:**
  - Numerical: e.g. `tenure`, `MonthlyCharges`, `TotalCharges`
  - Categorical: e.g. `Contract`, `PaymentMethod`, internet and phone service options, demographics

## Methodology

### 1. Data Understanding
- Loaded the dataset and inspected the initial records.
- Separated features into numerical and categorical groups and identified the target variable.

### 2. Preprocessing
- **Missing values:** `TotalCharges` contained blank entries (associated with new customers). These were coerced to `NaN` and the affected rows were dropped.
- **Encoding:** Converted the target from Yes/No to 1/0 and one-hot encoded categorical variables with `pd.get_dummies()`.
- **Train/test split:** 80% training, 20% testing.
- **Scaling:** Applied `StandardScaler` to continuous numerical variables to support convergence of the Logistic Regression solver.

### 3. Model Development
- Trained a `LogisticRegression` model on the training set.
- Generated churn predictions on the unseen test set.

### 4. Evaluation
- Measured accuracy, precision, recall, and F1-score.
- Analyzed the confusion matrix to understand true/false positives and negatives.

## Results

| Metric | Value |
|---|---|
| Accuracy | `<your value>` |
| Precision | `<your value>` |
| Recall | `<your value>` |
| F1-score | `<your value>` |

<!-- Add your confusion matrix image here: ![Confusion Matrix](./confusion_matrix.png) -->

**Observations**
- The dataset is imbalanced, with more customers staying than leaving, so most correct predictions fall into the true negative category.
- Precision and recall reveal a trade-off: a model with higher precision than recall is accurate when it flags a churner but misses some actual churners (false negatives).

## Key Findings

Customers most at risk of churning tend to be those with:
- **Month-to-month contracts**
- **Shorter tenure**
- **Higher monthly charges**

Identifying these segments lets a company focus retention campaigns where they are most likely to matter.

## Limitations

- Logistic Regression assumes a linear relationship between the features and the log-odds of churn, so it may miss non-linear or interacting patterns (for example, how having dependents combined with specific internet services affects churn).
- Class imbalance can bias the model toward the majority class. Techniques such as class weighting or resampling were not applied in this baseline.

## Future Work

- Compare against Random Forest and Gradient Boosting models.
- Address class imbalance (class weights, SMOTE) and tune the decision threshold to improve recall.
- Add cross-validation and ROC-AUC / precision-recall analysis.

## Tech Stack

Python, pandas, NumPy, scikit-learn

## How to Run

```bash
git clone <repository-url>
cd <repository-folder>
pip install pandas numpy scikit-learn
jupyter notebook
```

Download the dataset from the Kaggle link above and place it in the project folder before running the notebook.
