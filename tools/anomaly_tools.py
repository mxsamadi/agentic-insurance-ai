from pathlib import Path
from functools import lru_cache

import joblib

# Convert a regular Python function into a LangChain tool
# that can be registered with an LLM-powered agent.
from langchain_core.tools import tool

# Import shared functions for claim retrieval
# and feature preparation.
from tools.data_utils import get_claim, prepare_features


# ---------------------------------------------------------
# 1. Define the project root directory
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------
# 2. Load the trained Isolation Forest model
# ---------------------------------------------------------

# Cache the trained pipeline in memory to avoid
# repeatedly loading the model from disk.
#
# The saved pipeline contains:
#
# - Fitted ColumnTransformer
# - Fitted OneHotEncoder
# - Trained Isolation Forest model
# - Learned anomaly classification threshold
#
# No model retraining takes place here.

@lru_cache(maxsize=1)
def load_anomaly_model():
    """Load the trained Isolation Forest pipeline."""

    return joblib.load(
        ROOT / "models/anomaly_model.joblib"
    )


# ---------------------------------------------------------
# 3. Define the anomaly detection tool
# ---------------------------------------------------------

# The @tool decorator exposes the function's name,
# description, and input schema to an AI agent.
#
# Example user question:
#
# "Is claim CLM-000001 unusual?"
#
# The LLM can request the following tool call:
#
# Tool: detect_claim_anomaly
# Arguments: {"claim_id": "CLM-000001"}
#
# The agent runtime executes this function and
# returns the results to the LLM.
#
# The LLM itself does not calculate the anomaly score.

@tool
def detect_claim_anomaly(claim_id: str) -> dict:
    """Detect unusual characteristics in an insurance
    claim using a trained Isolation Forest model.

    Args:
        claim_id: Unique claim ID, such as CLM-000001.
    """

    # -----------------------------------------------------
    # 4. Retrieve the requested insurance claim
    # -----------------------------------------------------

    # Retrieve the claim from the cached insurance dataset.
    #
    # If the requested claim does not exist, get_claim()
    # raises a ValueError.
    #
    # Catch the exception and return a structured error
    # that the calling agent can interpret.
    #
    # Example:
    # {"error": "Claim CLM-999999 not found."}

    try:
        claim = get_claim(claim_id)
    except ValueError as error:
        return {"error": str(error)}


    # -----------------------------------------------------
    # 5. Prepare features for model inference
    # -----------------------------------------------------

    # Reproduce the same feature engineering steps
    # used during Isolation Forest training.
    #
    # - Calculate claim_to_repair_ratio.
    # - Remove claim_id.
    # - Remove policy_id.
    # - Remove is_fraud.
    #
    # The fitted pipeline automatically performs
    # one-hot encoding of claim_type.
    #
    # Both XGBoost and Isolation Forest use the same
    # prepare_features() utility function.

    features = prepare_features(claim)


    # -----------------------------------------------------
    # 6. Load the trained anomaly detection model
    # -----------------------------------------------------

    # Retrieve the fitted Isolation Forest pipeline.
    #
    # If the pipeline has already been loaded,
    # retrieve it directly from the cache.

    model = load_anomaly_model()


    # -----------------------------------------------------
    # 7. Calculate the continuous anomaly score
    # -----------------------------------------------------

    # Isolation Forest's score_samples() method returns
    # a numerical score for each observation.
    #
    # Scikit-learn uses the opposite sign of the
    # original Isolation Forest anomaly score.
    #
    # Therefore, lower score_samples() values indicate
    # more unusual observations.
    #
    # Example:
    #
    # Claim A: score_samples = -0.35
    # Claim B: score_samples = -0.72
    #
    # Claim B is more anomalous.
    #
    # We multiply the output by -1 so that higher
    # values represent greater abnormality.
    #
    # Claim A: anomaly_score = 0.35
    # Claim B: anomaly_score = 0.72
    #
    # [0] selects the score for the first observation,
    # because we are assessing one claim at a time.
    #
    # float() converts the NumPy numerical value
    # into a standard Python float.
    #
    # IMPORTANT:
    #
    # An anomaly score of 0.72 does not mean that
    # the claim has a 72% probability of fraud.
    #
    # It measures how easily the observation can
    # be isolated by the trained Isolation Forest.

    anomaly_score = float(
        -model.score_samples(features)[0]
    )


    # -----------------------------------------------------
    # 8. Generate the binary anomaly classification
    # -----------------------------------------------------

    # Isolation Forest's predict() method returns:
    #
    #  1 = Inlier  (normal observation)
    # -1 = Outlier (anomalous observation)
    #
    # Unlike XGBoost, Isolation Forest does not
    # return fraud classifications.
    #
    # The classification threshold was determined
    # during model training using:
    #
    # contamination=0.05
    #
    # This means approximately 5% of the training
    # observations fall below the decision threshold.
    #
    # The same learned threshold is applied to new
    # observations during inference.
    #
    # We do not manually define an anomaly threshold
    # inside this tool.
    #
    # [0] selects the first prediction.
    #
    # int() converts the NumPy integer into a
    # standard Python integer.

    prediction = int(model.predict(features)[0])


    # -----------------------------------------------------
    # 9. Convert the prediction into a Boolean value
    # -----------------------------------------------------

    # If prediction equals -1:
    #
    # is_anomaly = True
    #
    # If prediction equals 1:
    #
    # is_anomaly = False
    #
    # Boolean values make the results easier to use
    # in downstream agents, conditional routing,
    # validation rules, and human review decisions.

    is_anomaly = prediction == -1


    # -----------------------------------------------------
    # 10. Return structured anomaly detection results
    # -----------------------------------------------------

    # Return a Python dictionary containing the
    # quantitative model results.
    #
    # The AI agent can use this dictionary to explain
    # the findings and recommend further investigation.
    #
    # The actual fraud label is not returned.

    return {

        # Unique identifier of the assessed claim.
        "claim_id": claim_id,

        # Continuous anomaly score rounded to
        # four decimal places.
        #
        # Higher values indicate greater abnormality.
        "anomaly_score": round(anomaly_score, 4),

        # Boolean anomaly classification.
        #
        # True  = Anomalous
        # False = Inlier
        "is_anomaly": is_anomaly,

        # Convert the Boolean classification into
        # a human-readable description.
        #
        # This is a Python conditional expression:
        #
        # value_if_true if condition else value_if_false
        #
        # Equivalent to:
        #
        # if is_anomaly:
        #     anomaly_status = "Unusual"
        # else:
        #     anomaly_status = "Normal"

        "anomaly_status": (
            "Unusual" if is_anomaly else "Normal"
        ),

        # Identify the model that generated the results.
        "model": "Isolation Forest",

        # Responsible AI disclaimer.
        #
        # Statistical abnormality is not necessarily
        # evidence of fraudulent behavior.
        #
        # Similarly, a normal classification does not
        # establish that a claim is legitimate.
        #
        # Further investigation may be necessary.

        "disclaimer": (
            "An unusual claim is not necessarily "
            "fraudulent."
        )
    }