from pathlib import Path
from functools import lru_cache

import joblib

# Import the LangChain tool decorator.
#
# This decorator converts a regular Python function
# into a tool that can be made available to an LLM.

from langchain_core.tools import tool

# Import our reusable data utility functions.
#
# get_claim(): Retrieves a specific insurance claim.
# prepare_features(): Prepares features for inference.

from tools.data_utils import get_claim, prepare_features


# ---------------------------------------------------------
# 1. Define the project root directory
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------
# 2. Load the trained XGBoost model
# ---------------------------------------------------------

# Cache the trained model in memory.
#
# Without caching, every fraud risk assessment would
# require loading the model from disk.
#
# First call:
# Load model from disk -> Store in memory
#
# Subsequent calls:
# Retrieve the previously loaded model from memory
#
# This reduces inference latency and avoids repeated
# model deserialization.
#
# maxsize=1 is sufficient because this function takes
# no arguments and loads only one model.
#
# If the saved model changes, the cache must be cleared
# or the application restarted to load the new version.

@lru_cache(maxsize=1)
def load_risk_model():
    """Load the trained XGBoost pipeline."""

    # joblib.load() restores the previously trained
    # machine learning pipeline.
    #
    # The saved pipeline contains:
    #
    # 1. Fitted ColumnTransformer
    # 2. Fitted OneHotEncoder
    # 3. Trained XGBoost classifier
    #
    # We do not train the model again.
    # We simply reuse the previously trained model.
    #
    # Security note:
    # Only load Joblib files from trusted sources.

    return joblib.load(
        ROOT / "models/risk_model.joblib"
    )


# ---------------------------------------------------------
# 3. Define the fraud risk assessment tool
# ---------------------------------------------------------

# @tool is a LangChain decorator that wraps a Python
# function as a structured tool.
#
# LangChain uses the function's:
#
# - Name
# - Docstring
# - Parameter names
# - Parameter type hints
#
# to construct a tool definition that can be provided
# to an LLM.
#
# Tool name:
# assess_fraud_risk
#
# Input parameter:
# claim_id (string)
#
# Tool purpose:
# Assess fraud risk using a trained XGBoost model.
#
# When this tool is registered with an agent, the LLM
# can determine whether it is appropriate to use it.
#
# Example user question:
# "What is the fraud risk of CLM-000001?"
#
# The LLM can generate a tool call containing:
#
# Tool name: assess_fraud_risk
# Arguments: {"claim_id": "CLM-000001"}
#
# The agent runtime executes the Python function and
# returns its results to the LLM.
#
# Important:
# The LLM does not execute the Python function itself.
# It requests execution through the agent runtime.
#
# The decorator alone does not connect the function
# to an LLM. We must register the tool with an agent.

@tool
def assess_fraud_risk(claim_id: str) -> dict:
    """Assess the fraud risk of an insurance claim
    using a trained XGBoost model.

    Args:
        claim_id: Unique claim ID, such as CLM-000001.
    """

    # claim_id: str
    # Indicates that the expected input is a string.
    #
    # -> dict
    # Indicates that the function returns a dictionary.
    #
    # The docstring helps the LLM understand what the
    # tool does and when it should be used.


    # -----------------------------------------------------
    # 4. Retrieve the requested insurance claim
    # -----------------------------------------------------

    # Retrieve the claim from our insurance dataset.
    #
    # get_claim() returns a Pandas DataFrame containing
    # the requested insurance claim.
    #
    # If the claim does not exist, get_claim() raises
    # a ValueError.
    #
    # The try-except block catches that error and
    # returns a structured error message.
    #
    # Example:
    #
    # {"error": "Claim CLM-999999 not found."}
    #
    # This allows the agent to explain the problem
    # rather than attempting to score a nonexistent claim.
    #
    # Other exceptions, such as missing model files,
    # are not handled by this particular try-except block.

    try:
        claim = get_claim(claim_id)
    except ValueError as error:
        return {"error": str(error)}


    # -----------------------------------------------------
    # 5. Prepare features for model inference
    # -----------------------------------------------------

    # Apply the same feature preparation steps that
    # were used during model training.
    #
    # prepare_features() performs:
    #
    # 1. Claim-to-repair ratio calculation
    # 2. Removal of claim_id
    # 3. Removal of policy_id
    # 4. Removal of is_fraud
    #
    # Removing is_fraud prevents target leakage.
    #
    # The saved pipeline will automatically perform
    # one-hot encoding of the claim_type feature.

    features = prepare_features(claim)


    # -----------------------------------------------------
    # 6. Load the trained model
    # -----------------------------------------------------

    # Retrieve the fitted XGBoost pipeline.
    #
    # If the model is already cached, no additional
    # disk access is required.

    model = load_risk_model()


    # -----------------------------------------------------
    # 7. Generate the fraud risk score
    # -----------------------------------------------------

    # predict_proba() returns the model's estimated
    # probabilities for each target class.
    #
    # In our binary classification problem:
    #
    # Class 0 = Non-fraudulent claim
    # Class 1 = Fraudulent claim
    #
    # Example output:
    #
    # [[0.6862, 0.3138]]
    #
    # The output is a two-dimensional NumPy array.
    #
    # [0, 1] selects:
    #
    # Row 0: First observation
    # Column 1: Positive class (fraud)
    #
    # Therefore:
    #
    # risk_score = 0.3138
    #
    # float() converts the NumPy numerical value
    # into a standard Python float, which is easier
    # to serialize into JSON.
    #
    # Important:
    # Although predict_proba() returns probability-like
    # values, our model has not been calibrated.
    #
    # Class weighting during XGBoost training can also
    # affect the interpretation of these values.
    #
    # Therefore, we treat this output as a fraud risk
    # score rather than a reliable fraud probability.

    risk_score = float(
        model.predict_proba(features)[0, 1]
    )


    # -----------------------------------------------------
    # 8. Assign a business risk category
    # -----------------------------------------------------

    # Convert the continuous model score into an
    # interpretable business risk category.
    #
    # High risk:
    # risk_score >= 0.70
    #
    # Medium risk:
    # 0.40 <= risk_score < 0.70
    #
    # Low risk:
    # risk_score < 0.40
    #
    # These thresholds are business rules defined
    # outside the trained machine learning model.
    #
    # They are not learned by XGBoost.
    #
    # They were manually selected for demonstration
    # purposes and have not been optimized or validated.
    #
    # In a production environment, thresholds could
    # be selected based on:
    #
    # - Investigation capacity
    # - False positive costs
    # - False negative costs
    # - Precision-recall trade-offs
    # - Business risk appetite
    # - Expected financial impact
    #
    # A High risk classification does not establish
    # that a claim is fraudulent.

    if risk_score >= 0.7:
        risk_level = "High"
    elif risk_score >= 0.4:
        risk_level = "Medium"
    else:
        risk_level = "Low"


    # -----------------------------------------------------
    # 9. Return structured results
    # -----------------------------------------------------

    # Return the model results as a Python dictionary.
    #
    # Structured output is useful because downstream
    # agents can access individual fields rather than
    # extracting information from unstructured text.
    #
    # The LLM can use these results to:
    #
    # - Explain the fraud risk score.
    # - Communicate the assigned risk category.
    # - Recommend additional investigation.
    # - Combine results with other analytical tools.
    #
    # The actual fraud label (is_fraud) is intentionally
    # excluded from the returned results.

    return {

        # Unique identifier of the assessed claim.
        "claim_id": claim_id,

        # Round the model score to four decimal places.
        #
        # Example:
        # 0.31381245 becomes 0.3138.
        #
        # Risk classification above uses the original
        # unrounded score.
        "risk_score": round(risk_score, 4),

        # Business risk category derived from the score.
        "risk_level": risk_level,

        # Identify the machine learning model that
        # generated the risk score.
        "model": "XGBoost",

        # Retrieve the claim amount from the original
        # claim DataFrame.
        #
        # iloc[0] selects the first matching observation.
        #
        # float() converts the value into a standard
        # Python numerical type.
        "claim_amount": float(
            claim["claim_amount"].iloc[0]
        ),

        # Responsible AI disclaimer.
        #
        # Communicates the limitations of the model
        # and prevents the score from being presented
        # as definitive evidence of fraud.
        "disclaimer": (
            "Uncalibrated model score based on synthetic "
            "data. Not proof of fraud."
        )
    }