from pathlib import Path
import pandas as pd

# ---------------------------------------------------------
# 1. Load the synthetic dataset
# ---------------------------------------------------------

# Locate the CSV file relative to the current Python script.
# This avoids hardcoding an absolute file path.
data_path = Path(__file__).parent / "insurance_claims.csv"

# Read the CSV file into a Pandas DataFrame.
# Each row represents an insurance claim.
df = pd.read_csv(data_path)

# ---------------------------------------------------------
# 2. Dataset overview
# ---------------------------------------------------------

# Examine the dimensions of the dataset.
#
# len(df) returns the number of rows.
# df.shape[0] also returns the number of rows.
# df.shape[1] returns the number of columns.
#
# Expected dataset dimensions: 20000 rows and 14 columns.
# \n creates a new line for readable terminal output.

print("\n--- DATASET OVERVIEW ---")
print(f"Number of claims: {len(df):,}")
print(f"Number of columns: {df.shape[1]}")

# ---------------------------------------------------------
# 3. Data quality: Missing values
# ---------------------------------------------------------

# isnull() returns a Boolean DataFrame:
# True  = Missing value
# False = Non-missing value
#
# sum() counts the True values in each column.
#
# We expect no missing values because the dataset
# was generated programmatically.
#
# In real-world insurance data, missing values may require
# imputation, investigation, or other preprocessing.

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# ---------------------------------------------------------
# 4. Data quality: Duplicate claim IDs
# ---------------------------------------------------------

# duplicated() identifies repeated claim IDs.
# By default, the first occurrence is marked False,
# while subsequent occurrences are marked True.
#
# sum() counts the duplicate occurrences.
#
# Claim IDs should be unique because each row represents
# an individual insurance claim.
#
# Policy IDs, however, may repeat because a policy
# can have multiple claims.
#
# Duplicate claims could distort model training,
# fraud rates, and evaluation metrics.

print("\n--- DUPLICATE CLAIM IDs ---")
print(df["claim_id"].duplicated().sum())

# ---------------------------------------------------------
# 5. Target variable distribution and class imbalance
# ---------------------------------------------------------

# is_fraud is our binary target variable:
# 0 = Non-fraudulent claim
# 1 = Fraudulent claim
#
# value_counts() returns the number of observations
# belonging to each class.
#
# Fraud detection is typically an imbalanced classification
# problem because fraudulent claims are relatively rare.

print("\n--- FRAUD DISTRIBUTION ---")
print(df["is_fraud"].value_counts())

# The mean of a binary variable equals the proportion
# of observations belonging to class 1.
#
# Fraud rate = Number of fraudulent claims / Total claims.
#
# Class imbalance is important because a model predicting
# every claim as non-fraudulent may achieve high accuracy
# while failing to identify any fraudulent claims.
#
# Later, we address class imbalance using scale_pos_weight
# in XGBoost and evaluate performance using metrics
# such as ROC-AUC, Average Precision, Precision@K,
# and Recall@K.

print(f"\nFraud rate: {df['is_fraud'].mean():.2%}")

# ---------------------------------------------------------
# 6. Select features for exploratory analysis
# ---------------------------------------------------------

# Select numerical features to investigate their
# relationships with the fraud target.
#
# This list is only used for exploratory analysis.
# It does not restrict the features used for model training.
#
# Expected relationships are based on our synthetic
# fraud generation formula.

features = [

    # Higher claim amounts may be indirectly associated
    # with fraud through the claim-to-value ratio.
    "claim_amount",

    # Recently purchased policies have higher simulated
    # fraud risk. Expected negative relationship.
    "policy_age_days",

    # Multiple previous claims increase simulated
    # fraud risk. Expected positive relationship.
    "previous_claims",

    # Longer reporting delays increase simulated
    # fraud risk. Expected positive relationship.
    "days_to_report",

    # Missing police reports increase simulated
    # fraud risk. Expected negative relationship.
    "police_report",

    # Having no witnesses increases simulated
    # fraud risk. Expected negative relationship.
    "witness_count",

    # High claim amounts relative to vehicle value
    # increase simulated fraud risk.
    # Expected positive relationship.
    "claim_to_value_ratio"
]

# ---------------------------------------------------------
# 7. Compare fraudulent and non-fraudulent claims
# ---------------------------------------------------------

# groupby("is_fraud") separates observations into
# fraudulent and non-fraudulent groups.
#
# [features] selects the numerical variables of interest.
#
# mean() calculates the average of each feature
# separately for each fraud class.
#
# .T transposes the resulting DataFrame so that features
# appear as rows and fraud classes appear as columns.
#
# round(3) rounds the results to three decimal places.
#
# This allows us to investigate whether fraudulent
# claims exhibit the expected risk characteristics.
#
# For binary features such as police_report, the mean
# represents the proportion of claims with value 1.
#
# Example:
# police_report mean = 0.75
# This means 75% of claims in that group have a report.
#
# Differences in group means indicate associations,
# not necessarily causal relationships.

print("\n--- FRAUD VS NON-FRAUD COMPARISON ---")
print(df.groupby("is_fraud")[features].mean().T.round(3))

# ---------------------------------------------------------
# 8. Calculate fraud rate by claim type
# ---------------------------------------------------------

# groupby("claim_type") groups claims into categories:
# Collision, Theft, Fire, and Other.
#
# ["is_fraud"] selects the binary target variable.
#
# mean() calculates the fraud proportion within
# each claim category.
#
# mul(100) converts the proportion into a percentage.
#
# round(2) rounds the percentage to two decimal places.
#
# sort_values(ascending=False) sorts claim types from
# the highest fraud rate to the lowest.
#
# Important:
# Claim type was not included in the synthetic fraud
# probability formula and was generated independently
# of the other initial features.
#
# Therefore, differences in observed fraud rates across
# claim types are expected to arise from random variation
# rather than an explicitly simulated claim-type effect.

print("\n--- FRAUD RATE BY CLAIM TYPE ---")
print(
    df.groupby("claim_type")["is_fraud"]
    .mean()
    .mul(100)
    .round(2)
    .sort_values(ascending=False)
)

# ---------------------------------------------------------
# 9. Calculate feature correlations with fraud
# ---------------------------------------------------------

# features + ["is_fraud"] combines the selected predictors
# with the binary target variable.
#
# corr() calculates the Pearson correlation matrix
# by default.
#
# Pearson correlation measures the strength and direction
# of a linear relationship between two variables:
#
# r = Cov(X, Y) / (Std(X) * Std(Y))
#
# Correlation ranges from -1 to +1:
#
# +1 = Perfect positive linear relationship
#  0 = No linear correlation
# -1 = Perfect negative linear relationship
#
# When one variable is binary and the other is continuous,
# Pearson correlation is equivalent to point-biserial
# correlation.
#
# ["is_fraud"] selects only the correlations between
# each feature and the target variable.
#
# sort_values(ascending=False) sorts correlations
# from the most positive to the most negative.
#
# round(3) rounds correlations to three decimal places.
#
# The correlation of is_fraud with itself is 1.
#
# Important:
# Weak Pearson correlation does not necessarily mean
# a feature has no predictive value.
#
# Our synthetic fraud labels were generated using
# nonlinear threshold effects, multiple risk indicators,
# and probabilistic Bernoulli sampling.
#
# For example, policy age affects simulated fraud risk
# only when the policy is younger than 90 days.
# Pearson correlation may not fully capture this effect.
#
# Tree-based models such as XGBoost can learn nonlinear
# threshold relationships between predictors and fraud.

print("\n--- CORRELATION WITH FRAUD ---")
print(
    df[features + ["is_fraud"]]
    .corr()["is_fraud"]
    .sort_values(ascending=False)
    .round(3)
)