from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from xgboost import XGBClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report
)

# ---------------------------------------------------------
# 1. Define project paths
# ---------------------------------------------------------

# __file__ represents the current Python script.
# resolve() returns its resolved absolute path.
#
# parents[0] = models directory
# parents[1] = project root directory
#
# Using relative project paths makes the code portable
# across different computers and deployment environments.

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------
# 2. Load the synthetic insurance claims dataset
# ---------------------------------------------------------

# Each row represents an insurance claim.
# The dataset contains 20,000 synthetic observations
# with binary fraud labels generated probabilistically.

df = pd.read_csv(ROOT / "data/insurance_claims.csv")

# ---------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------

# Calculate the ratio between the claim amount and
# the estimated repair cost.
#
# Example:
# Claim amount = $20000
# Repair estimate = $10000
# Claim-to-repair ratio = 2.0
#
# This feature helps the model identify discrepancies
# between the requested claim amount and repair estimates.
#
# Our synthetic fraud generation formula increases
# fraud risk when:
#
# claim_amount > 1.8 * repair_estimate
#
# For positive repair estimates, this is equivalent to:
#
# claim_to_repair_ratio > 1.8
#
# Creating this feature makes the relationship easier
# for tree-based models to learn.
#
# A large discrepancy is a risk indicator, not proof
# of fraudulent behavior.
#
# The calculation assumes repair_estimate is positive.
# Real-world data would require additional validation
# to prevent division by zero or invalid ratios.

df["claim_to_repair_ratio"] = (
    df["claim_amount"] / df["repair_estimate"]
)

# ---------------------------------------------------------
# 4. Separate predictors and target variable
# ---------------------------------------------------------

# X contains the independent variables (predictors).
# y contains the dependent variable (binary target).
#
# Remove claim_id:
# A unique identifier with no intended predictive meaning.
#
# Remove policy_id:
# An identifier used for grouped splitting rather than
# as a predictive feature.
#
# Remove is_fraud:
# Including the target variable in the predictors would
# cause direct target leakage.
#
# After feature engineering and removing these columns,
# X contains 12 predictors.

X = df.drop(columns=["claim_id", "policy_id", "is_fraud"])

# Binary classification target:
# 0 = Non-fraudulent claim
# 1 = Fraudulent claim

y = df["is_fraud"]

# ---------------------------------------------------------
# 5. Grouped train-test splitting
# ---------------------------------------------------------

# Use GroupShuffleSplit instead of ordinary random splitting.
#
# Multiple claims may belong to the same insurance policy.
# A regular random split could place claims from the same
# policy in both training and testing datasets.
#
# In real-world insurance data, claims belonging to the
# same policy may share underlying characteristics.
#
# Grouped splitting prevents policy-level overlap and
# reduces the risk of overly optimistic model evaluation.
#
# n_splits=1:
# Generate one train-test split.
#
# test_size=0.2:
# Assign approximately 20% of unique policy groups
# to the testing dataset.
#
# This does not necessarily mean exactly 20% of claims,
# because policies may contain different numbers of claims.
#
# random_state=42:
# Ensure reproducibility.
#
# Note:
# GroupShuffleSplit does not stratify by fraud status.
# Training and testing fraud rates may therefore differ.
#
# Our synthetic policy IDs were randomly assigned, so
# grouped splitting primarily demonstrates good modeling
# practice rather than correcting realistic policy-level
# dependencies in this particular dataset.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

# splitter.split() returns an iterator containing pairs
# of training and testing row positions.
#
# next() retrieves the first pair because we only
# requested one split.
#
# groups=df["policy_id"] ensures that all observations
# belonging to the same policy remain in one dataset.

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["policy_id"])
)

# iloc selects observations using integer row positions.
#
# Use the same indices for predictors and target labels
# to preserve the correct feature-target alignment.

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# ---------------------------------------------------------
# 6. Handle class imbalance
# ---------------------------------------------------------

# Fraud detection is typically an imbalanced binary
# classification problem because fraudulent claims
# represent a relatively small percentage of observations.
#
# A model predicting every claim as non-fraudulent
# could achieve high accuracy while detecting no fraud.
#
# Count the number of negative and positive observations
# in the training dataset only.
#
# Boolean conditions return True or False.
# sum() counts the number of True values.

negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

# Calculate the ratio of negative to positive observations.
#
# Example:
# Non-fraudulent claims = 15000
# Fraudulent claims = 1000
#
# scale_pos_weight = 15000 / 1000 = 15
#
# XGBoost will assign greater weight to positive-class
# observations during optimization.
#
# This increases the contribution of fraudulent claims
# to the training objective, helping the model learn
# patterns associated with the minority class.
#
# For binary logistic loss, the unweighted loss is:
#
# Loss = -[y * log(p) + (1-y) * log(1-p)]
#
# scale_pos_weight increases the weight applied to
# observations where y = 1.
#
# Unlike oversampling or SMOTE, class weighting does
# not generate additional observations.
#
# Important:
# Class weighting may improve minority-class detection,
# but it can also affect probability calibration.
# The resulting scores should not automatically be
# interpreted as calibrated real-world fraud probabilities.
#
# This calculation assumes at least one positive
# observation exists in the training dataset.

scale_pos_weight = negative / positive

# Display dataset sizes and fraud rates to verify
# the resulting train-test distribution.

print(f"Training claims: {len(X_train):,}")
print(f"Testing claims: {len(X_test):,}")
print(f"Training fraud rate: {y_train.mean():.2%}")
print(f"Testing fraud rate: {y_test.mean():.2%}")
print(f"Scale pos weight: {scale_pos_weight:.2f}")

# ---------------------------------------------------------
# 7. Preprocess categorical features
# ---------------------------------------------------------

# Machine learning models generally require numerical
# representations of categorical variables.
#
# claim_type contains four categories:
# Collision, Theft, Fire, and Other.
#
# OneHotEncoder creates a separate binary feature for
# each category observed during training.
#
# Example:
#
# Claim type | Collision | Theft | Fire | Other
# Collision  |     1     |   0   |   0  |   0
# Theft      |     0     |   1   |   0  |   0
# Fire       |     0     |   0   |   1  |   0
#
# One-hot encoding avoids introducing an artificial
# ordinal relationship between claim categories.
#
# handle_unknown="ignore":
# If a previously unseen claim type appears during
# prediction, the encoder represents it with zeros
# across the corresponding encoded columns instead
# of raising an error.
#
# ColumnTransformer allows different transformations
# to be applied to different subsets of features.
#
# remainder="passthrough":
# Keep all remaining numerical features unchanged.
#
# Assuming all four claim types appear during training,
# the number of predictors increases from 12 to 15:
#
# 11 numerical features + 4 encoded categorical features.
#
# We do not standardize numerical features because
# decision-tree-based models generally do not require
# feature scaling.

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["claim_type"]
        )
    ],
    remainder="passthrough"
)

# ---------------------------------------------------------
# 8. Define the XGBoost classification model
# ---------------------------------------------------------

# XGBoost stands for Extreme Gradient Boosting.
#
# It builds an ensemble of decision trees sequentially.
# Each new tree attempts to improve the predictions
# of the existing ensemble by optimizing an objective
# function using gradient information.
#
# Unlike Random Forest, which trains trees independently,
# gradient boosting builds trees sequentially.
#
# For binary classification, the model combines the
# contributions of multiple trees into a raw score
# (margin), then applies a logistic transformation.
#
# Simplified model:
#
# F(x) = F_0 + learning_rate * sum(f_t(x))
#
# p(x) = 1 / (1 + exp(-F(x)))
#
# Where:
# F_0 = Initial model margin
# f_t = Contribution of tree t
# F(x) = Final raw prediction score
# p(x) = Logistic-transformed prediction
#
# XGBoost uses both first-order gradients and second-order
# Hessians to optimize its tree structure and leaf weights.
#
# Its objective combines prediction loss and regularization:
#
# Objective = Training loss + Model complexity penalty
#
# Regularization helps control overfitting.

model = XGBClassifier(

    # Number of boosting rounds.
    #
    # For this binary tree-based classifier, 200 boosting
    # rounds normally produce 200 sequential trees.
    #
    # More trees can improve learning but may increase
    # computational cost and overfitting.
    n_estimators=200,

    # Maximum depth of each decision tree.
    #
    # A depth of 3 allows the model to capture nonlinear
    # relationships and interactions while limiting
    # individual tree complexity.
    #
    # A complete binary tree of depth 3 can have
    # at most 8 leaf nodes.
    max_depth=3,

    # Shrinkage parameter controlling how much each
    # new tree contributes to the existing ensemble.
    #
    # A learning rate of 0.05 means that each tree's
    # contribution is scaled by 0.05.
    #
    # Smaller learning rates generally require more
    # boosting rounds but can improve generalization.
    learning_rate=0.05,

    # Randomly sample approximately 80% of training
    # observations for each boosting iteration.
    #
    # Row subsampling introduces randomness and can
    # reduce overfitting.
    subsample=0.8,

    # Randomly sample approximately 80% of available
    # features when constructing each tree.
    #
    # Column subsampling can reduce dependence on
    # individual predictors and improve generalization.
    colsample_bytree=0.8,

    # Increase the contribution of positive-class
    # observations to the training objective.
    #
    # Calculated from the training class distribution.
    scale_pos_weight=scale_pos_weight,

    # L1 regularization on leaf weights.
    #
    # L1 penalty = alpha * sum(abs(w_j))
    #
    # Encourages smaller leaf weights and may shrink
    # some leaf weights to exactly zero.
    #
    # This is not equivalent to directly removing
    # features as in Lasso regression.
    reg_alpha=0.1,

    # L2 regularization on leaf weights.
    #
    # L2 penalty = 0.5 * lambda * sum(w_j**2)
    #
    # Penalizes large leaf weights, helping prevent
    # individual trees from making overly extreme
    # prediction adjustments.
    reg_lambda=1.0,

    # Evaluation metric: area under the precision-recall
    # curve, as implemented by XGBoost.
    #
    # Precision-recall metrics are particularly useful
    # for imbalanced classification problems.
    #
    # Important:
    # eval_metric specifies an evaluation metric,
    # not the objective function being optimized.
    #
    # The classifier still uses its default binary
    # logistic objective.
    #
    # No validation set or early stopping is configured
    # in this implementation.
    eval_metric="aucpr",

    # Set the random seed for reproducibility.
    random_state=42,

    # Use all available CPU threads where supported.
    #
    # This can accelerate model training.
    n_jobs=-1
)

# ---------------------------------------------------------
# 9. Build the machine learning pipeline
# ---------------------------------------------------------

# Combine preprocessing and model training into
# a single Scikit-learn Pipeline.
#
# Pipeline execution order:
#
# Raw features
#     |
#     v
# ColumnTransformer
#     |
#     v
# One-hot encoding + numerical features
#     |
#     v
# XGBoost classifier
#     |
#     v
# Fraud risk score
#
# Advantages:
#
# 1. Ensures consistent preprocessing during training
#    and inference.
#
# 2. Fits the preprocessing transformation using only
#    training data, avoiding preprocessing leakage.
#
# 3. Allows the entire fitted pipeline to be saved
#    as one reusable object.
#
# 4. Simplifies deployment and integration with
#    our Agentic AI tools.
#
# Note:
# The claim-to-repair feature is engineered outside
# this pipeline. It must also be calculated consistently
# when preparing new claims for inference.

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# ---------------------------------------------------------
# 10. Train the model
# ---------------------------------------------------------

# fit() first fits the preprocessing transformation
# using X_train.
#
# It then transforms X_train into numerical features
# and trains the XGBoost classifier using y_train.
#
# The testing dataset is not used during model fitting.
#
# The model learns predictive relationships between
# insurance claim characteristics and synthetic
# fraud labels.

pipeline.fit(X_train, y_train)

# ---------------------------------------------------------
# 11. Generate predictions on unseen testing data
# ---------------------------------------------------------

# predict_proba() returns two columns for binary
# classification:
#
# Column 0 = Estimated score for class 0 (non-fraud)
# Column 1 = Estimated score for class 1 (fraud)
#
# Example:
#
# [[0.85, 0.15],
#  [0.30, 0.70],
#  [0.60, 0.40]]
#
# [:, 1] selects the second column for every observation.
#
# Result:
# [0.15, 0.70, 0.40]
#
# These scores are used to rank claims by predicted
# fraud risk.
#
# Because the model uses class weighting and synthetic
# data, these scores should not be interpreted as
# calibrated real-world fraud probabilities.

y_prob = pipeline.predict_proba(X_test)[:, 1]

# predict() returns binary class predictions using
# the classifier's default decision threshold of 0.5.
#
# Example:
#
# Fraud score | Predicted class
#    0.15     |       0
#    0.70     |       1
#    0.40     |       0
#
# Binary predictions are used for threshold-dependent
# metrics such as precision, recall, and F1-score.
#
# The default threshold is not necessarily optimal
# for insurance fraud investigations.

y_pred = pipeline.predict(X_test)

# ---------------------------------------------------------
# 12. Evaluate model performance
# ---------------------------------------------------------

print("\n--- MODEL PERFORMANCE ---")

# ROC-AUC:
# Area Under the Receiver Operating Characteristic Curve.
#
# The ROC curve plots:
#
# True Positive Rate (TPR) = TP / (TP + FN)
#
# against:
#
# False Positive Rate (FPR) = FP / (FP + TN)
#
# across different classification thresholds.
#
# ROC-AUC measures the model's ability to rank fraudulent
# claims above non-fraudulent claims.
#
# AUC = 0.5: Random ranking
# AUC = 1.0: Perfect ranking
# AUC < 0.5: Worse than random ranking
#
# For example, an ROC-AUC of 0.70 means that a randomly
# selected fraudulent claim receives a higher score than
# a randomly selected non-fraudulent claim approximately
# 70% of the time, counting ties as half.
#
# ROC-AUC evaluates ranking discrimination rather than
# probability calibration or classification accuracy.

print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# Average Precision (AP):
#
# Summarizes the precision-recall curve across different
# classification thresholds.
#
# Precision = TP / (TP + FP)
#
# Recall = TP / (TP + FN)
#
# Average Precision is calculated as a weighted average
# of precision values, where the weights represent
# increases in recall:
#
# AP = sum((Recall_n - Recall_previous) * Precision_n)
#
# AP is particularly useful for imbalanced classification
# because it focuses on positive-class detection.
#
# Higher AP indicates better precision-recall performance.
#
# Note:
# Scikit-learn's Average Precision is not exactly the
# same as trapezoidal PR-AUC or XGBoost's aucpr metric.

print(
    f"Average Precision: "
    f"{average_precision_score(y_test, y_prob):.4f}"
)

# The positive-class prevalence provides the standard
# no-skill baseline for precision-recall evaluation.
#
# Example:
# If the testing fraud rate is 5%, the random-ranking
# precision baseline is approximately 0.05.
#
# If Average Precision = 0.15, then the model's AP is
# three times the prevalence baseline.
#
# This provides context for interpreting AP because
# an apparently low AP may still represent meaningful
# improvement in a highly imbalanced dataset.

print(f"Random ranking baseline: {y_test.mean():.4f}")

# ---------------------------------------------------------
# 13. Classification report
# ---------------------------------------------------------

# The classification report evaluates binary predictions
# using the model's default classification threshold.
#
# Confusion matrix terminology:
#
# TP = Fraudulent claim correctly predicted as fraud
# TN = Non-fraudulent claim correctly predicted as non-fraud
# FP = Non-fraudulent claim incorrectly predicted as fraud
# FN = Fraudulent claim incorrectly predicted as non-fraud
#
# Precision:
# TP / (TP + FP)
#
# Of the claims predicted as fraudulent, what proportion
# actually have a fraud label?
#
# Recall:
# TP / (TP + FN)
#
# Of all fraudulent claims, what proportion did
# the model successfully identify?
#
# F1-score:
# 2 * Precision * Recall / (Precision + Recall)
#
# Harmonic mean of precision and recall.
#
# Support:
# Number of actual observations belonging to each class.
#
# Accuracy:
# (TP + TN) / Total observations
#
# Macro average:
# Unweighted average of class-level metrics.
#
# Weighted average:
# Average of class-level metrics weighted by
# the number of observations in each class.
#
# zero_division=0:
# Return zero for undefined precision or recall
# instead of producing division-by-zero warnings.

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred, zero_division=0))

# ---------------------------------------------------------
# 14. Evaluate investigation performance using top-K
# ---------------------------------------------------------

# In real-world insurance fraud detection, investigation
# teams have limited resources and cannot investigate
# every insurance claim.
#
# Instead of relying only on a classification threshold,
# we rank claims by predicted fraud risk and select
# the K highest-scoring claims for potential review.
#
# This evaluates the model as a prioritization tool.
#
# Assume the investigation team has the capacity
# to review 500 claims from the testing dataset.
#
# min() ensures that K does not exceed the number
# of available testing observations.

k = min(500, len(y_test))

# np.argsort(y_prob):
# Returns integer positions that would sort the fraud
# scores in ascending order.
#
# [::-1]:
# Reverses the order so the highest scores appear first.
#
# [:k]:
# Selects the first K positions.
#
# Example:
#
# y_prob = [0.30, 0.90, 0.10, 0.75]
#
# np.argsort(y_prob) = [2, 0, 3, 1]
#
# Reversed indices = [1, 3, 0, 2]
#
# If K = 2:
# top_k_indices = [1, 3]
#
# These correspond to the claims with scores
# of 0.90 and 0.75.

top_k_indices = np.argsort(y_prob)[::-1][:k]

# Retrieve the actual fraud labels of the selected
# top-K claims using their integer positions.
#
# Because the labels contain zeros and ones,
# sum() returns the number of fraudulent claims
# within the selected investigation population.
#
# We use iloc because argsort() returns positions,
# not the original DataFrame index labels.

fraud_in_top_k = y_test.iloc[top_k_indices].sum()

# Precision@K:
#
# Number of fraudulent claims in the top K
# divided by the total number of selected claims.
#
# Example:
# 100 fraudulent claims among the top 500 claims.
#
# Precision@500 = 100 / 500 = 20%
#
# This means 20% of the prioritized claims have
# an actual fraud label in our synthetic dataset.
#
# Higher precision means fewer investigation resources
# are spent reviewing non-fraudulent claims.

precision_at_k = fraud_in_top_k / k

# Recall@K:
#
# Number of fraudulent claims in the top K
# divided by the total number of fraudulent claims
# in the testing dataset.
#
# Example:
# Total fraudulent claims in test data = 200
# Fraudulent claims in top 500 = 100
#
# Recall@500 = 100 / 200 = 50%
#
# This means reviewing the top 500 claims would capture
# 50% of all fraudulent claims in the testing dataset.
#
# Precision@K and Recall@K provide operationally useful
# metrics when investigation capacity is limited.
#
# These calculations assume a nonempty testing dataset
# containing at least one positive observation.

recall_at_k = fraud_in_top_k / y_test.sum()

print("\n--- INVESTIGATION PERFORMANCE ---")
print(f"Precision@{k}: {precision_at_k:.2%}")
print(f"Recall@{k}: {recall_at_k:.2%}")
print(f"Fraud cases in top {k}: {fraud_in_top_k}")

# ---------------------------------------------------------
# 15. Save the trained machine learning pipeline
# ---------------------------------------------------------

# Define the output path for the trained model artifact.
#
# The saved object contains:
#
# 1. Fitted ColumnTransformer
# 2. Fitted OneHotEncoder
# 3. Trained XGBoost classifier
# 4. Pipeline configuration
#
# Saving the complete pipeline ensures that categorical
# preprocessing remains consistent during inference.

model_path = ROOT / "models/risk_model.joblib"

# Joblib serializes the fitted pipeline to disk.
#
# This allows us to reuse the trained model without
# retraining it for every insurance claim investigation.
#
# Later, our risk assessment tool loads the pipeline:
#
# pipeline = joblib.load(model_path)
#
# fraud_score = pipeline.predict_proba(claim_features)[0, 1]
#
# The Risk Agent calls this tool to obtain quantitative
# fraud risk scores and uses an LLM to interpret them.
#
# Security note:
# Only load Joblib artifacts from trusted sources,
# because deserialization can execute arbitrary code.

joblib.dump(pipeline, model_path)

print(f"\nModel saved to: {model_path}")