from langchain_core.tools import tool
from tools.data_utils import get_claim


# ---------------------------------------------------------
# 1. Define the claim investigation tool
# ---------------------------------------------------------

# The @tool decorator converts this Python function
# into a LangChain tool that can be registered with
# an LLM-powered agent.
#
# Unlike our risk and anomaly detection tools,
# this tool does not load a trained ML model.
#
# Instead, it retrieves claim information and applies
# predefined rules to identify potential risk indicators.
#
# This approach is called rule-based analysis.
#
# The rules are deterministic, meaning that the same
# input data will always produce the same results.

@tool
def investigate_claim(claim_id: str) -> dict:
    """Retrieve claim details and identify potential
    risk indicators for an insurance investigation.

    Args:
        claim_id: Unique claim ID, such as CLM-000001.
    """

    # -----------------------------------------------------
    # 2. Retrieve the requested insurance claim
    # -----------------------------------------------------

    # get_claim() returns a Pandas DataFrame containing
    # the requested insurance claim.
    #
    # .iloc[0] selects the first row and converts
    # the single-row DataFrame into a Pandas Series.
    #
    # Unlike the previous two tools, we do not need
    # a two-dimensional DataFrame because we are not
    # passing the observation to a machine learning model.
    #
    # A Series allows us to access individual values:
    #
    # claim["claim_amount"]
    # claim["policy_age_days"]
    # claim["previous_claims"]
    #
    # If the claim does not exist, catch the ValueError
    # and return a structured error message.

    try:
        claim = get_claim(claim_id).iloc[0]
    except ValueError as error:
        return {"error": str(error)}


    # -----------------------------------------------------
    # 3. Initialize the risk indicators list
    # -----------------------------------------------------

    # Create an empty Python list to store all detected
    # risk indicators associated with the claim.
    #
    # Each business rule is evaluated independently.
    #
    # Therefore, a single claim can trigger multiple
    # risk indicators.
    #
    # We use separate if statements instead of
    # if-elif statements because we want to identify
    # every applicable indicator.

    risk_indicators = []


    # -----------------------------------------------------
    # 4. Check for recently purchased policies
    # -----------------------------------------------------

    # Flag claims associated with insurance policies
    # that are less than 90 days old.
    #
    # A claim shortly after purchasing a policy may
    # warrant additional verification of policy dates,
    # coverage, and the circumstances of the loss.
    #
    # However, legitimate accidents can also occur
    # immediately after purchasing insurance.
    #
    # The 90-day threshold is a predefined rule based
    # on our synthetic data generation assumptions.

    if claim["policy_age_days"] < 90:
        risk_indicators.append("Recently purchased policy")


    # -----------------------------------------------------
    # 5. Check previous claim history
    # -----------------------------------------------------

    # Flag policyholders with three or more previous claims.
    #
    # Multiple claims may warrant additional review
    # of historical claim activity.
    #
    # However, claim frequency can also be influenced
    # by legitimate factors such as exposure, driving
    # behavior, and environmental conditions.
    #
    # This rule does not establish fraudulent behavior.

    if claim["previous_claims"] >= 3:
        risk_indicators.append("Multiple previous claims")


    # -----------------------------------------------------
    # 6. Check the claim-to-vehicle-value ratio
    # -----------------------------------------------------

    # Claim-to-value ratio:
    #
    # claim_amount / vehicle_value
    #
    # Example:
    #
    # Claim amount = $18000
    # Vehicle value = $20000
    #
    # Claim-to-value ratio = 18000 / 20000 = 0.90
    #
    # A ratio greater than 0.80 triggers this indicator.
    #
    # Such claims may require additional verification
    # of vehicle valuation and damage estimates.
    #
    # Legitimate total-loss claims may also have
    # high claim-to-value ratios.

    if claim["claim_to_value_ratio"] > 0.8:
        risk_indicators.append("High claim-to-value ratio")


    # -----------------------------------------------------
    # 7. Check delayed claim reporting
    # -----------------------------------------------------

    # Flag claims reported more than 10 days after
    # the loss event.
    #
    # Delayed reporting may make it more difficult
    # to verify the circumstances of the incident.
    #
    # However, delays can also have legitimate causes,
    # such as hospitalization or delayed discovery
    # of damage.
    #
    # The threshold is a synthetic project assumption,
    # not a universal insurance reporting requirement.

    if claim["days_to_report"] > 10:
        risk_indicators.append("Delayed claim reporting")


    # -----------------------------------------------------
    # 8. Check police report availability
    # -----------------------------------------------------

    # In our dataset:
    #
    # police_report = 1 means a report is available.
    # police_report = 0 means no report is available.
    #
    # A missing police report may indicate that
    # additional documentation should be requested.
    #
    # However, not every insurance claim requires
    # a police report.
    #
    # Its absence does not establish fraud.

    if claim["police_report"] == 0:
        risk_indicators.append("No police report")


    # -----------------------------------------------------
    # 9. Check witness availability
    # -----------------------------------------------------

    # Flag claims with no recorded witnesses.
    #
    # Witness statements may provide independent
    # verification of an incident.
    #
    # However, many legitimate accidents occur
    # without witnesses.
    #
    # This indicator should be interpreted together
    # with the circumstances of the claim.

    if claim["witness_count"] == 0:
        risk_indicators.append("No witnesses")


    # -----------------------------------------------------
    # 10. Check claim and repair cost discrepancies
    # -----------------------------------------------------

    # Compare the claim amount with the repair estimate.
    #
    # The rule is equivalent to:
    #
    # claim_amount / repair_estimate > 1.8
    #
    # assuming a positive repair estimate.
    #
    # Example:
    #
    # Claim amount = $20000
    # Repair estimate = $10000
    #
    # 20000 > 1.8 * 10000
    # 20000 > 18000
    #
    # Therefore, the indicator is triggered.
    #
    # The claim amount exceeds the repair estimate
    # by more than 80%.
    #
    # This may warrant verification of itemized costs,
    # supporting documents, and additional covered losses.
    #
    # The discrepancy may have legitimate explanations.

    if claim["claim_amount"] > 1.8 * claim["repair_estimate"]:
        risk_indicators.append("Claim and repair cost discrepancy")


    # -----------------------------------------------------
    # 11. Return structured investigation results
    # -----------------------------------------------------

    # Return the original claim information together
    # with all detected risk indicators.
    #
    # This provides the AI agent with factual evidence
    # that it can use when generating an investigation
    # report.
    #
    # We explicitly select which fields to return
    # rather than returning the entire claim record.
    #
    # The actual synthetic fraud label (is_fraud)
    # is intentionally excluded to prevent the agent
    # from accessing the known fraud outcome.
    #
    # Convert Pandas and NumPy values into standard
    # Python types to support JSON serialization.

    return {

        # Unique claim identifier.
        "claim_id": claim_id,

        # Type of insurance claim:
        # Collision, Theft, Fire, or Other.
        "claim_type": str(claim["claim_type"]),

        # Financial information.
        "claim_amount": float(claim["claim_amount"]),
        "vehicle_value": float(claim["vehicle_value"]),
        "repair_estimate": float(claim["repair_estimate"]),

        # Policy and historical claim information.
        "policy_age_days": int(claim["policy_age_days"]),
        "previous_claims": int(claim["previous_claims"]),

        # Number of days between the loss event
        # and claim reporting.
        "days_to_report": int(claim["days_to_report"]),

        # Convert the binary police report indicator
        # into a Boolean value.
        #
        # bool(1) = True
        # bool(0) = False
        "police_report": bool(claim["police_report"]),

        # Number of recorded witnesses.
        "witness_count": int(claim["witness_count"]),

        # Claim amount relative to vehicle value.
        "claim_to_value_ratio": float(
            claim["claim_to_value_ratio"]
        ),

        # List containing every triggered business rule.
        #
        # Example:
        #
        # [
        #     "Recently purchased policy",
        #     "No witnesses"
        # ]
        "risk_indicators": risk_indicators,

        # Count the number of triggered indicators.
        #
        # This is a simple count, not a weighted
        # risk score or probability of fraud.
        #
        # Different indicators may have different
        # levels of importance.
        "number_of_indicators": len(risk_indicators),

        # Responsible AI disclaimer.
        #
        # The identified indicators support human
        # investigation rather than automated
        # claim denial or fraud determination.
        "disclaimer": (
            "Risk indicators require human review "
            "and do not establish fraud."
        )
    }