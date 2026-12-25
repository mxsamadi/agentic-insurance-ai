from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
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
# This makes the code portable across different
# computers and deployment environments.

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------
# 2. Load the synthetic insurance claims dataset
# ---------------------------------------------------------

# Load the same dataset used by the XGBoost risk model.
#
# Although the dataset contains fraud labels, Isolation
# Forest does not require these labels during training.
#
# We retain the labels for subsequent model evaluation.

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
# This feature helps identify unusual discrepancies
# between claim amounts and estimated repair costs.
#
# Unlike XGBoost, Isolation Forest does not learn whether
# this discrepancy is associated with fraud labels.
#
# Instead, it attempts to identify observations that
# are unusual relative to the training population.
#
# The calculation assumes positive repair estimates.
# Real-world applications would require validation
# to prevent division by zero or invalid ratios.

df["claim_to_repair_ratio"] = (
    df["claim_amount"] / df["repair_estimate"]
)

# ---------------------------------------------------------
# 4. Separate features and labels
# ---------------------------------------------------------

# Remove claim_id and policy_id because they are
# identifiers rather than meaningful predictors.
#
# Including arbitrary identifiers could introduce
# artificial patterns into the anomaly detection model.
#
# Remove is_fraud because it represents the target label
# and should not be available to the unsupervised model.
#
# X contains the 12 original and engineered predictors.

X = df.drop(columns=["claim_id", "policy_id", "is_fraud"])

# Retain fraud labels for evaluation purposes only.
#
# 0 = Non-fraudulent claim
# 1 = Fraudulent claim
#
# These labels will not be used when fitting the model.

y = df["is_fraud"]

# ---------------------------------------------------------
# 5. Grouped train-test splitting
# ---------------------------------------------------------

# Use the same grouped train-test splitting strategy
# as the XGBoost fraud risk model.
#
# This ensures that both models are evaluated on the
# same testing observations, assuming the dataset and
# row ordering remain unchanged.
#
# This makes their ranking performance more comparable.
#
# GroupShuffleSplit prevents claims belonging to the
# same insurance policy from appearing in both datasets.
#
# n_splits=1:
# Generate one train-test split.
#
# test_size=0.2:
# Assign approximately 20% of unique policy groups
# to the testing dataset.
#
# random_state=42:
# Reproduce the same train-test split.
#
# Note:
# The split is based on policy groups, not individual
# observations, and is not stratified by fraud status.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

# Retrieve the first pair of training and testing indices.
#
# groups=df["policy_id"] ensures that claims associated
# with the same policy remain in one dataset.
#
# Although y is passed to split(), GroupShuffleSplit
# does not use the fraud labels to stratify the split.

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["policy_id"])
)

# Select training and testing features using integer
# row positions.

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

# Retain only testing labels.
#
# Unlike supervised learning, we do not need y_train
# because Isolation Forest learns from feature values
# rather than labeled outcomes.

y_test = y.iloc[test_idx]

# ---------------------------------------------------------
# 6. Preprocess categorical features
# ---------------------------------------------------------

# Isolation Forest requires numerical input.
#
# OneHotEncoder converts claim_type into separate
# binary features for each observed category.
#
# Example:
#
# Claim type | Collision | Fire | Other | Theft
# Collision  |     1     |  0   |   0   |   0
# Fire       |     0     |  1   |   0   |   0
# Theft      |     0     |  0   |   0   |   1
#
# One-hot encoding avoids imposing an artificial
# numerical ordering on claim categories.
#
# handle_unknown="ignore":
# Previously unseen categories are represented by zeros
# across the encoded categorical columns.
#
# remainder="passthrough":
# Keep all remaining numerical features unchanged.
#
# Assuming all four claim types appear during training,
# the transformed dataset contains 15 features:
#
# 11 numerical features + 4 encoded categorical features.
#
# Standardization is generally unnecessary for Isolation
# Forest because its splits are based on individual
# feature ranges rather than distance calculations.
#
# However, feature selection remains important because
# irrelevant or redundant features can affect anomaly
# detection performance.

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
# 7. Define the Isolation Forest model
# ---------------------------------------------------------

# Isolation Forest is an unsupervised anomaly detection
# algorithm based on randomized decision trees.
#
# Unlike supervised classification, it does not learn
# a relationship between predictors and fraud labels.
#
# Instead, it attempts to isolate unusual observations.
#
# Core principle:
#
# Anomalous observations are often rare and different
# from the majority of observations.
#
# Therefore, they tend to require fewer random splits
# to become isolated.
#
# Example:
#
# Claim amounts:
# [3000, 4000, 5000, 6000, 7000, 100000]
#
# A claim amount of $100000 may be isolated with
# relatively few splits because it is far away from
# the majority of observations.
#
# Typical observations generally require more splits
# because they are surrounded by similar observations.
#
# ---------------------------------------------------------
# How an isolation tree works
# ---------------------------------------------------------
#
# 1. Randomly select a subset of training observations.
#
# 2. Randomly select a feature.
#
# 3. Randomly select a split value between the minimum
#    and maximum values of that feature at the node.
#
# 4. Divide observations into two groups.
#
# 5. Repeat recursively until observations are isolated
#    or a stopping condition is reached.
#
# 6. Calculate the path length required to reach
#    each observation's terminal node.
#
# When multiple observations remain in a terminal node,
# an expected additional path-length adjustment is used.
#
# Isolation Forest builds many such trees and calculates
# an average adjusted path length for each observation.
#
# Short average path length:
# Observation is relatively easy to isolate.
# Potential anomaly.
#
# Long average path length:
# Observation is relatively difficult to isolate.
# Potentially normal observation.
#
# ---------------------------------------------------------
# Mathematical anomaly score
# ---------------------------------------------------------
#
# The original Isolation Forest anomaly score is:
#
# s(x, psi) = 2 ** (-E[h(x)] / c(psi))
#
# Where:
#
# x = Observation being evaluated
#
# psi = Number of observations sampled per tree
#
# h(x) = Adjusted path length for observation x
#
# E[h(x)] = Average adjusted path length across trees
#
# c(psi) = Expected path length used for normalization
#
# For psi > 1:
#
# c(psi) = 2 * H(psi - 1) - 2 * (psi - 1) / psi
#
# H(i) is the harmonic number:
#
# H(i) = 1 + 1/2 + 1/3 + ... + 1/i
#
# The normalization accounts for the relationship
# between sample size and expected tree path length.
#
# Interpretation of the original anomaly score:
#
# Score approaching 1:
# Observation is highly unusual.
#
# Score around 0.5:
# Path length is close to the reference expectation.
#
# Score approaching 0:
# Observation is relatively difficult to isolate.
#
# Important:
# An anomaly score is not a probability of fraud.

model = IsolationForest(

    # Number of isolation trees in the ensemble.
    #
    # Each tree is constructed using randomized
    # observations and feature splits.
    #
    # Averaging across many trees helps stabilize
    # anomaly scores and reduce random variation.
    #
    # More trees generally increase computational cost
    # but may improve score stability.
    n_estimators=200,

    # Expected proportion of anomalous observations
    # in the training population.
    #
    # contamination=0.05 sets the decision threshold
    # using approximately the most anomalous 5% of
    # training observations.
    #
    # It does not mean that exactly 5% of testing
    # observations will be classified as anomalies.
    #
    # The testing anomaly rate can differ depending
    # on the distribution of the testing data.
    #
    # Important:
    # Contamination controls the classification
    # threshold, not the underlying tree construction
    # or raw anomaly ranking.
    #
    # It also does not represent the fraud rate.
    # Unusual claims are not necessarily fraudulent.
    contamination=0.05,

    # Maximum number of training observations sampled
    # to construct each isolation tree.
    #
    # Each tree uses 256 observations when at least
    # 256 training observations are available.
    #
    # With the default bootstrap=False, observations
    # are sampled without replacement within each tree.
    #
    # Isolation Forest uses relatively small samples
    # because anomalies are often easier to isolate
    # without requiring the entire training dataset.
    #
    # This also makes the algorithm computationally
    # efficient for large datasets.
    #
    # The maximum tree depth is determined approximately
    # by ceil(log2(max_samples)).
    #
    # For max_samples=256:
    #
    # ceil(log2(256)) = 8
    max_samples=256,

    # Set the random seed to reproduce the random
    # sampling and tree construction.
    random_state=42,

    # Use all available CPU threads where supported
    # during model fitting.
    n_jobs=-1
)

# ---------------------------------------------------------
# 8. Build the machine learning pipeline
# ---------------------------------------------------------

# Combine preprocessing and Isolation Forest into
# a single reusable Scikit-learn Pipeline.
#
# Pipeline execution order:
#
# Raw claim features
#         |
#         v
# ColumnTransformer
#         |
#         v
# One-hot encoding + numerical features
#         |
#         v
# Isolation Forest
#         |
#         v
# Anomaly score and anomaly classification
#
# Advantages:
#
# 1. Ensures consistent preprocessing during training
#    and inference.
#
# 2. Fits the encoder using training observations only.
#
# 3. Prevents preprocessing leakage from the test set.
#
# 4. Allows preprocessing and the fitted model to be
#    saved together as a single artifact.
#
# 5. Simplifies integration with the Anomaly Agent.
#
# Note:
# The claim-to-repair ratio is calculated outside
# the pipeline and must be reproduced during inference.

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# ---------------------------------------------------------
# 9. Train the unsupervised anomaly detection model
# ---------------------------------------------------------

# fit() first fits the preprocessing transformation
# using X_train.
#
# It then transforms X_train into numerical features
# and constructs the isolation trees.
#
# Notice that we do not pass y_train.
#
# Supervised learning:
# pipeline.fit(X_train, y_train)
#
# Unsupervised learning:
# pipeline.fit(X_train)
#
# The model learns which observations are unusual
# relative to the training population.
#
# The training dataset may contain both fraudulent
# and non-fraudulent claims.
#
# Isolation Forest does not know which claims belong
# to either fraud class.

pipeline.fit(X_train)

# ---------------------------------------------------------
# 10. Calculate anomaly scores
# ---------------------------------------------------------

# Scikit-learn's score_samples() returns the opposite
# of the original Isolation Forest anomaly score.
#
# Therefore, lower score_samples() values indicate
# more anomalous observations.
#
# Example:
#
# Claim A: score_samples = -0.35
# Claim B: score_samples = -0.72
#
# Claim B is more anomalous because its score is lower.
#
# However, for investigation ranking and model evaluation,
# we want higher scores to represent greater abnormality.
#
# Multiplying the scores by -1 reverses their direction.
#
# Claim A: anomaly_score = 0.35
# Claim B: anomaly_score = 0.72
#
# Now Claim B has the higher anomaly score.
#
# This makes anomaly scores easier to interpret and
# compatible with ranking metrics such as ROC-AUC
# and Average Precision, where higher scores should
# indicate stronger evidence for the positive class.
#
# Important:
# An anomaly score of 0.72 does not mean that a claim
# has a 72% probability of being fraudulent.

anomaly_scores = -pipeline.score_samples(X_test)

# ---------------------------------------------------------
# 11. Identify anomalous observations
# ---------------------------------------------------------

# Isolation Forest's predict() method returns:
#
#  1 = Inlier (normal observation)
# -1 = Outlier (anomalous observation)
#
# These are anomaly classifications, not fraud labels.
#
# The classification threshold is determined during
# training using the contamination parameter.
#
# Scikit-learn defines:
#
# decision_function(X) = score_samples(X) - offset_
#
# Where offset_ is the learned threshold.
#
# decision_function(X) < 0:
# Observation is classified as an anomaly (-1).
#
# decision_function(X) >= 0:
# Observation is classified as an inlier (1).
#
# With contamination=0.05, the offset is selected
# so that approximately 5% of training observations
# fall below the decision threshold, subject to ties.
#
# The model does not automatically select the top 5%
# of each new testing dataset.

predictions = pipeline.predict(X_test)

# Convert anomaly predictions into Boolean values.
#
# True  = Anomalous observation
# False = Normal observation
#
# Example:
#
# predictions = [1, -1, 1, -1]
#
# anomalies = [False, True, False, True]
#
# This makes it easy to calculate anomaly counts
# and anomaly rates.

anomalies = predictions == -1

# ---------------------------------------------------------
# 12. Evaluate anomaly detection performance
# ---------------------------------------------------------

print("\n--- ANOMALY MODEL PERFORMANCE ---")

# Display the total number of testing observations.

print(f"Testing claims: {len(X_test):,}")

# Since anomalies is a Boolean array, sum() counts
# the number of observations classified as anomalies.

print(f"Detected anomalies: {anomalies.sum():,}")

# The mean of a Boolean array represents the proportion
# of True values.
#
# Anomaly rate = Detected anomalies / Total claims.
#
# This is different from the fraud rate.
#
# Example:
#
# Testing claims = 4000
# Detected anomalies = 220
#
# Anomaly rate = 220 / 4000 = 5.5%
#
# The testing anomaly rate does not have to equal
# the contamination parameter of 5%.

print(f"Anomaly rate: {anomalies.mean():.2%}")

# ---------------------------------------------------------
# 13. Evaluate anomaly ranking using fraud labels
# ---------------------------------------------------------

# Although Isolation Forest is trained without labels,
# we can evaluate its anomaly scores against the known
# synthetic fraud labels in the testing dataset.
#
# This answers a specific business question:
#
# Are unusual insurance claims more likely to be
# fraudulent in our synthetic dataset?
#
# It does not directly measure whether every detected
# anomaly is a genuine statistical anomaly.
#
# Fraud and abnormality are related but distinct concepts.
#
# A legitimate claim may be highly unusual.
# A fraudulent claim may resemble normal claims.
#
# Therefore, an effective anomaly detection model
# does not necessarily achieve high fraud detection AUC.

# ROC-AUC:
#
# Measures how effectively anomaly scores rank
# fraudulent claims above non-fraudulent claims.
#
# AUC = 0.5: Random ranking
# AUC = 1.0: Perfect ranking
# AUC < 0.5: Worse than random ranking
#
# Example:
#
# An ROC-AUC of 0.65 means that a randomly selected
# fraudulent claim receives a higher anomaly score
# than a randomly selected non-fraudulent claim
# approximately 65% of the time, counting ties as half.
#
# Unlike the XGBoost model, Isolation Forest was not
# explicitly optimized to distinguish these two classes.

print(
    f"ROC-AUC: "
    f"{roc_auc_score(y_test, anomaly_scores):.4f}"
)

# Average Precision (AP):
#
# Summarizes precision-recall performance across
# different anomaly score thresholds.
#
# Precision = TP / (TP + FP)
#
# Recall = TP / (TP + FN)
#
# AP is particularly useful when fraud represents
# a small percentage of the overall population.
#
# It measures how well fraudulent claims are
# concentrated among higher anomaly scores.
#
# We use continuous anomaly scores rather than binary
# anomaly predictions to evaluate ranking performance.

print(
    f"Average Precision: "
    f"{average_precision_score(y_test, anomaly_scores):.4f}"
)

# The testing fraud rate provides the standard
# no-skill precision-recall baseline.
#
# Example:
#
# Testing fraud rate = 5%
# Baseline = 0.05
#
# Average Precision = 0.10
#
# AP is twice the prevalence baseline.
#
# This provides context when evaluating performance
# on an imbalanced dataset.

print(f"Random ranking baseline: {y_test.mean():.4f}")

# ---------------------------------------------------------
# 14. Evaluate investigation performance using top-K
# ---------------------------------------------------------

# Insurance investigation teams have limited resources.
#
# Rather than investigating every claim classified as
# anomalous, we can prioritize claims according to
# their continuous anomaly scores.
#
# Assume the investigation team has the capacity
# to review 500 claims.
#
# Select the 500 highest-scoring observations.
#
# min() ensures that K does not exceed the number
# of available testing observations.
#
# Note:
# The top 500 claims are selected independently of
# the binary anomaly classification threshold.
#
# Therefore, some top-K claims may be classified
# as inliers by Isolation Forest.

k = min(500, len(X_test))

# np.argsort(anomaly_scores):
# Returns the integer positions that would sort
# anomaly scores in ascending order.
#
# [::-1]:
# Reverses the order so that the highest anomaly
# scores appear first.
#
# [:k]:
# Selects the K highest-scoring observations.
#
# Example:
#
# anomaly_scores = [0.35, 0.72, 0.41, 0.65]
#
# np.argsort(anomaly_scores) = [0, 2, 3, 1]
#
# Reversed indices = [1, 3, 2, 0]
#
# If K = 2:
# top_k = [1, 3]
#
# These observations have anomaly scores of
# 0.72 and 0.65.

top_k = np.argsort(anomaly_scores)[::-1][:k]

# Retrieve the actual fraud labels corresponding
# to the selected top-K observations.
#
# Since the fraud labels contain zeros and ones,
# sum() returns the number of fraudulent claims
# among the selected observations.
#
# We use iloc because argsort() returns integer
# positions rather than original index labels.

fraud_in_top_k = y_test.iloc[top_k].sum()

# ---------------------------------------------------------
# 15. Display investigation performance metrics
# ---------------------------------------------------------

print("\n--- INVESTIGATION PERFORMANCE ---")

# Precision@K:
#
# Number of fraudulent claims in the top K
# divided by the number of selected claims.
#
# Example:
#
# Top K = 500
# Fraudulent claims in top K = 75
#
# Precision@500 = 75 / 500 = 15%
#
# This means 15% of the prioritized claims have
# an actual fraud label in our synthetic dataset.
#
# Higher precision can improve investigation efficiency
# by reducing the number of non-fraudulent claims
# selected for review.

print(f"Precision@{k}: {fraud_in_top_k / k:.2%}")

# Recall@K:
#
# Number of fraudulent claims in the top K
# divided by the total number of fraudulent claims
# in the testing dataset.
#
# Example:
#
# Total fraudulent claims = 200
# Fraudulent claims in top 500 = 75
#
# Recall@500 = 75 / 200 = 37.5%
#
# This means reviewing the top 500 claims would
# identify 37.5% of all fraudulent claims in the
# testing dataset.
#
# These calculations assume a nonempty testing dataset
# containing at least one positive observation.

print(f"Recall@{k}: {fraud_in_top_k / y_test.sum():.2%}")

# Display the actual number of fraudulent claims
# among the selected top-K observations.

print(f"Fraud cases in top {k}: {fraud_in_top_k}")

# ---------------------------------------------------------
# 16. Save the trained anomaly detection pipeline
# ---------------------------------------------------------

# Define the location of the trained model artifact.
#
# The saved pipeline contains:
#
# 1. Fitted ColumnTransformer
# 2. Fitted OneHotEncoder
# 3. Trained Isolation Forest
# 4. Learned anomaly classification threshold
# 5. Pipeline configuration
#
# Saving the complete pipeline ensures consistent
# preprocessing and anomaly detection during inference.

model_path = ROOT / "models/anomaly_model.joblib"

# Serialize the fitted pipeline using Joblib.
#
# This allows the model to be reused without retraining
# it for every insurance claim investigation.
#
# Later, the anomaly detection tool loads the model:
#
# pipeline = joblib.load(model_path)
#
# Calculate the anomaly score:
#
# anomaly_score = -pipeline.score_samples(claim_features)[0]
#
# Determine whether the claim is anomalous:
#
# is_anomaly = pipeline.predict(claim_features)[0] == -1
#
# The Anomaly Agent calls this tool and uses an LLM
# to interpret the quantitative results.
#
# Security note:
# Only load Joblib artifacts from trusted sources,
# because deserialization can execute arbitrary code.

joblib.dump(pipeline, model_path)

print(f"\nModel saved to: {model_path}")