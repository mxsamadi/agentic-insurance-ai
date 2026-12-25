from pathlib import Path
from functools import lru_cache
import pandas as pd

# ---------------------------------------------------------
# 1. Define the project root directory
# ---------------------------------------------------------

# __file__ represents the current Python script.
# resolve() returns its resolved absolute path.
#
# parents[0] = tools directory
# parents[1] = project root directory
#
# This allows us to access the dataset from any directory
# without hardcoding an absolute file path.

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------
# 2. Load and cache the insurance claims dataset
# ---------------------------------------------------------

# lru_cache stands for Least Recently Used Cache.
#
# It is a Python decorator that stores the results of
# previous function calls in memory.
#
# Without caching, every call to load_claims() would
# read the CSV file from disk again.
#
# With caching:
#
# First call:
# Read CSV file -> Create DataFrame -> Store in cache
#
# Subsequent calls:
# Retrieve the existing DataFrame from memory
#
# maxsize=1 means the cache stores a maximum of one
# function result.
#
# Since load_claims() takes no arguments and always
# loads the same dataset, one cached result is sufficient.
#
# Benefits:
# - Reduces repeated disk I/O.
# - Reduces data loading latency.
# - Improves efficiency when multiple agents access claims.
#
# Limitation:
# If the CSV file changes, the cached DataFrame will not
# automatically update.
#
# We can manually clear the cache using:
#
# load_claims.cache_clear()

@lru_cache(maxsize=1)
def load_claims():
    """Load the insurance claims dataset."""

    # Read the CSV file and return a Pandas DataFrame.
    # The returned DataFrame is stored in the cache.

    return pd.read_csv(ROOT / "data/insurance_claims.csv")


# ---------------------------------------------------------
# 3. Retrieve an individual insurance claim
# ---------------------------------------------------------

# This function accepts a claim ID and retrieves the
# corresponding observation from the dataset.
#
# Example:
#
# get_claim("CLM-000001")
#
# claim_id: str is a Python type hint indicating that
# the expected input is a string.
#
# Type hints improve readability and support development
# tools, but Python does not automatically enforce them
# at runtime.

def get_claim(claim_id: str):
    """Retrieve a claim using its unique identifier."""

    # Load the dataset.
    #
    # If the dataset has already been loaded, this
    # retrieves the cached DataFrame from memory.

    df = load_claims()

    # Boolean indexing:
    #
    # df["claim_id"] == claim_id
    #
    # Creates a Boolean Series containing True for
    # matching claim IDs and False for all other rows.
    #
    # df[condition] returns only the matching rows.
    #
    # Since claim IDs are unique in our synthetic dataset,
    # we expect exactly one matching observation.
    #
    # The result remains a Pandas DataFrame rather than
    # being converted into a Series.
    #
    # This is useful because our machine learning
    # pipeline expects two-dimensional input:
    #
    # (number_of_observations, number_of_features)

    claim = df[df["claim_id"] == claim_id]

    # Check whether the requested claim exists.
    #
    # claim.empty returns True if the DataFrame is empty.
    #
    # If no matching claim is found, raise a ValueError
    # with a descriptive error message.
    #
    # The calling tool can catch this exception and
    # return an appropriate error to the AI agent.
    #
    # This prevents the system from attempting to score
    # or investigate a nonexistent insurance claim.

    if claim.empty:
        raise ValueError(f"Claim {claim_id} not found.")

    # Return a copy of the retrieved observation.
    #
    # This allows downstream functions to modify the
    # claim without modifying the original cached dataset.
    #
    # Protecting the cached dataset is important because
    # multiple tools and agents may access it.

    return claim.copy()


# ---------------------------------------------------------
# 4. Prepare features for machine learning inference
# ---------------------------------------------------------

# Inference means using an already-trained machine
# learning model to generate predictions on input data.
#
# During training, we created an engineered feature
# and removed identifiers and the target variable.
#
# We must apply the same feature preparation steps
# during inference.
#
# Otherwise, the model may receive inconsistent
# features or produce an error.
#
# Both XGBoost and Isolation Forest use this function.
#
# Centralizing feature preparation reduces code
# duplication and helps prevent training-serving skew.
#
# Training-serving skew occurs when data preparation
# during model training differs from preparation
# during deployment or inference.

def prepare_features(claim):
    """Prepare features for machine learning inference."""

    # Create a separate copy of the claim DataFrame.
    #
    # This prevents feature engineering and column
    # removal from modifying the input claim.
    #
    # The original claim may still be needed by the
    # investigation tool to retrieve claim details.

    features = claim.copy()

    # Reproduce the same engineered feature used
    # during training of both machine learning models.
    #
    # Claim-to-repair ratio:
    #
    # claim_amount / repair_estimate
    #
    # Example:
    #
    # Claim amount = $15000
    # Repair estimate = $10000
    # Claim-to-repair ratio = 1.5
    #
    # This helps represent discrepancies between
    # the claim amount and estimated repair cost.
    #
    # The calculation assumes a positive repair estimate.
    # Production data would require additional validation.

    features["claim_to_repair_ratio"] = (
        features["claim_amount"] /
        features["repair_estimate"]
    )

    # Remove columns that were excluded during training.
    #
    # claim_id:
    # Unique claim identifier, not a predictive feature.
    #
    # policy_id:
    # Policy identifier used for grouped train-test
    # splitting, not model prediction.
    #
    # is_fraud:
    # Actual fraud label.
    #
    # Removing is_fraud prevents direct target leakage.
    # The model must generate predictions without
    # knowing the actual fraud outcome.
    #
    # errors="ignore":
    # If any specified column does not exist, Pandas
    # will skip that column instead of raising a KeyError.
    #
    # This allows the function to prepare new claims
    # that do not yet have an is_fraud label.
    #
    # Note:
    # This does not validate whether all required
    # predictive features are present.

    features = features.drop(
        columns=["claim_id", "policy_id", "is_fraud"],
        errors="ignore"
    )

    # Return the prepared DataFrame containing
    # the 12 predictors expected by our models.
    #
    # We do not perform one-hot encoding here because
    # the fitted machine learning pipelines already
    # contain the ColumnTransformer and OneHotEncoder.
    #
    # The saved pipelines automatically perform
    # categorical encoding during inference.

    return features