# Import our custom citation validation function.
# This checks whether citations in the generated analysis
# correspond to the retrieved investigation guidelines.
from guardrails.citation_validator import validate_citations

from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Pydantic is used to define the expected structure
# of the LLM-generated validation response.
from pydantic import BaseModel, Field

from workflows.state import InvestigationState


# ---------------------------------------------------------
# 1. Configure the environment
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

# Load the OpenAI API key.
load_dotenv(ROOT / ".env")


# ---------------------------------------------------------
# 2. Initialize the validation LLM
# ---------------------------------------------------------

# The LLM acts as an evaluator rather than
# a generator of the original investigation analysis.
#
# This approach is commonly called LLM-as-a-Judge.
#
# We use the same underlying model as our other agents,
# but provide different instructions and responsibilities.

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# ---------------------------------------------------------
# 3. Define the structured validation output
# ---------------------------------------------------------

# Pydantic defines the expected structure of the
# validation response.
#
# Instead of receiving an unstructured paragraph,
# we receive four predefined fields.

class ValidationResult(BaseModel):

    # Indicates whether the LLM considers
    # the investigation acceptable.
    passed: bool

    # List of identified problems, such as:
    #
    # - Unsupported conclusions
    # - Incorrect numerical results
    # - Fabricated evidence
    # - Misinterpretation of model scores
    #
    # An empty list indicates that the LLM
    # did not identify any issues.

    issues: list[str] = Field(
        description="Unsupported claims or validation issues"
    )

    # Natural language explanation of the validation decision.
    feedback: str

    # Indicates whether the LLM recommends human review.
    human_review_required: bool


# Configure the LLM to return a validated
# ValidationResult object.
#
# This allows us to directly access:
#
# review.passed
# review.issues
# review.feedback
# review.human_review_required
#
# This configuration does not itself make an API call.

validator = llm.with_structured_output(ValidationResult)


# ---------------------------------------------------------
# 4. Define the Validation Agent
# ---------------------------------------------------------

def validation_agent(state: InvestigationState) -> dict:
    """Validate investigation results and agent analyses."""

    # Increment the validation attempt counter.
    #
    # If no previous attempt exists, start at zero.
    #
    # This tracks validation attempts but does not
    # automatically implement a retry mechanism.

    attempts = state.get("validation_attempts", 0) + 1

    # Retrieve the original investigation plan.
    required = state.get("required_agents", [])

    # Retrieve the agents that completed their work.
    completed = state.get("completed_agents", [])

    # Initialize the validation issues list using
    # any errors already recorded in the shared state.
    #
    # list() creates a separate copy so that appending
    # issues does not modify the original errors list.

    issues = list(state.get("errors", []))


    # =====================================================
    # PHASE 1: DETERMINISTIC VALIDATION
    # =====================================================
    #
    # These checks use traditional Python logic.
    # No LLM calls or API tokens are required.


    # -----------------------------------------------------
    # 5. Check whether required agents completed their work
    # -----------------------------------------------------

    # Compare the investigation plan against
    # the completed agents list.
    #
    # Example:
    #
    # required = ["risk_agent", "anomaly_agent"]
    # completed = ["risk_agent"]
    #
    # The Anomaly Agent is missing, so validation
    # should identify an incomplete investigation.

    for agent in required:
        if agent not in completed:
            issues.append(f"Missing agent result: {agent}")


    # -----------------------------------------------------
    # 6. Map agents to their expected state fields
    # -----------------------------------------------------

    # Each specialized agent stores its structured
    # tool output in a different shared state field.
    #
    # This dictionary allows us to retrieve the
    # corresponding result dynamically.

    result_keys = {
        "risk_agent": "risk_result",
        "anomaly_agent": "anomaly_result",
        "investigation_agent": "investigation_result"
    }


    # -----------------------------------------------------
    # 7. Validate required tool outputs
    # -----------------------------------------------------

    for agent in required:

        # Retrieve the structured result associated
        # with the current agent.
        #
        # Example:
        #
        # agent = "risk_agent"
        # result_keys[agent] = "risk_result"
        #
        # Therefore:
        # result = state.get("risk_result")

        result = state.get(result_keys[agent])

        # Check whether the result is missing,
        # empty, or contains an error.

        if not result or "error" in result:
            issues.append(f"Invalid result from {agent}")

        # Verify that the result belongs to the
        # insurance claim currently being investigated.
        #
        # This prevents results from different claims
        # from being accidentally combined.

        elif result.get("claim_id") != state["claim_id"]:
            issues.append(f"Claim ID mismatch in {agent}")


    # -----------------------------------------------------
    # 8. Verify that an investigation plan exists
    # -----------------------------------------------------

    # An empty required_agents list means that
    # no specialized agents were selected.
    #
    # We should not approve an investigation
    # without an established plan.

    if not required:
        issues.append("No investigation plan available")


    # -----------------------------------------------------
    # 9. Validate the XGBoost risk score
    # -----------------------------------------------------

    # Retrieve the original risk model output.
    risk = state.get("risk_result")

    # Only validate the risk score if a result exists
    # and the tool did not report an error.

    if risk and "error" not in risk:

        score = risk.get("risk_score")

        # Check that the score is numeric.
        #
        # Examples of invalid values:
        # "high", None, "0.85"

        if not isinstance(score, (int, float)):
            issues.append("Invalid risk score")

        # The XGBoost score returned by our risk tool
        # must be between zero and one.
        #
        # This checks the numerical range.
        # It does not establish probability calibration
        # or verify the score against the trained model.

        elif not 0 <= score <= 1:
            issues.append("Risk score outside valid range")


    # -----------------------------------------------------
    # 10. Deterministic RAG citation validation
    # -----------------------------------------------------

    # Only perform citation validation when the
    # Investigation Agent was required.
    #
    # The Risk and Anomaly Agents do not retrieve
    # investigation guidelines from ChromaDB.

    if "investigation_agent" in required:

        # Retrieve the Investigation Agent's
        # structured tool results.
        #
        # Use an empty dictionary if the result
        # is missing or None.

        investigation = (
            state.get("investigation_result") or {}
        )

        # Retrieve the actual guideline sections
        # returned by the RAG retrieval tool.
        #
        # These represent the authorized sources
        # available to the Investigation Agent.

        guidelines = investigation.get(
            "retrieved_guidelines", []
        )

        # Retrieve the natural language investigation
        # analysis generated by the LLM.

        analysis = state.get(
            "investigation_analysis", ""
        )

        # Compare citations appearing in the analysis
        # against the retrieved guideline sections.
        #
        # This is a deterministic validation function,
        # not another LLM call.

        citation_result = validate_citations(
            analysis,
            guidelines
        )

        # Check whether citation validation failed.

        if not citation_result["passed"]:

            issues.append(
                "Deterministic citation validation failed."
            )

            # Identify citations that were not included
            # in the retrieved guideline sections.
            #
            # For example, the LLM might cite Section 99
            # even though only Sections 2, 3, and 6
            # were retrieved.

            if citation_result["invalid_citations"]:

                issues.append(
                    "Unauthorized citations: "
                    + ", ".join(
                        citation_result["invalid_citations"]
                    )
                )

            # Identify cases where the generated
            # analysis contains no required citations.

            if citation_result["missing_citations"]:

                issues.append(
                    "Required source citations are missing."
                )

            # Verify that guideline evidence was
            # actually retrieved.

            if not guidelines:

                issues.append(
                    "No retrieved guidelines available."
                )


    # -----------------------------------------------------
    # 11. Stop if deterministic validation fails
    # -----------------------------------------------------

    # If any deterministic issues were identified,
    # reject the investigation before calling the LLM.
    #
    # This is an example of fail-closed architecture.
    #
    # The workflow does not release normal investigation
    # findings when required validation checks fail.
    #
    # This also avoids unnecessary API costs.

    if issues:
        return {
            "validation_passed": False,

            # Combine all identified issues into
            # a single readable feedback string.
            "validation_feedback": "; ".join(issues),

            "validation_attempts": attempts,

            # Failed investigations require human review.
            "human_review_required": True,

            "execution_log": [
                "Deterministic validation failed"
            ]
        }


    # =====================================================
    # PHASE 2: LLM-BASED VALIDATION
    # =====================================================
    #
    # If deterministic checks pass, use the LLM
    # to evaluate the meaning and factual consistency
    # of the generated analyses.


    # -----------------------------------------------------
    # 12. Construct the validation prompt
    # -----------------------------------------------------

    # Provide the evaluator with:
    #
    # - Original user request
    # - Claim ID
    # - Structured XGBoost results
    # - Generated risk analysis
    # - Structured Isolation Forest results
    # - Generated anomaly analysis
    # - Claim details and retrieved guidelines
    # - Generated investigation analysis
    #
    # The evaluator can compare the generated statements
    # against the original evidence.
    #
    # This is a form of groundedness evaluation.
    #
    # Missing results are acceptable when the
    # corresponding agent was not required.

    prompt = f"""
    You are an independent AI model validation agent.

    User request:
    {state["question"]}

    Claim ID:
    {state["claim_id"]}

    XGBoost result:
    {state.get("risk_result")}

    Risk analysis:
    {state.get("risk_analysis")}

    Isolation Forest result:
    {state.get("anomaly_result")}

    Anomaly analysis:
    {state.get("anomaly_analysis")}

    Claim investigation result:
    {state.get("investigation_result")}

    Investigation analysis:
    {state.get("investigation_analysis")}

    Evaluate whether:
    1. Analyses are supported by tool results.
    2. Numerical results are reported accurately.
    3. No claim details or evidence were fabricated.
    4. Anomalies are distinguished from fraud.
    5. Risk scores are not presented as calibrated
       fraud probabilities.
    6. No automatic claim denial is recommended.
    7. Synthetic data limitations are acknowledged.
    8. The requested task has been addressed.

    Missing results are acceptable when the corresponding
    agent was not required for the user's request.

    Fail validation if material issues are identified.
    Recommend human review when appropriate.
    """


    # -----------------------------------------------------
    # 13. Execute the LLM-based evaluation
    # -----------------------------------------------------

    # Send the evidence and evaluation instructions
    # to GPT-4.1-mini.
    #
    # This step consumes OpenAI API tokens.
    #
    # The returned review is a Pydantic
    # ValidationResult object.
    #
    # Structured output ensures the expected response
    # format, not the correctness of the evaluation.

    review = validator.invoke(prompt)


    # =====================================================
    # PHASE 3: FINAL DECISION AND HUMAN REVIEW
    # =====================================================


    # -----------------------------------------------------
    # 14. Apply deterministic human review rules
    # -----------------------------------------------------

    # Retrieve the Isolation Forest result.
    #
    # Use an empty dictionary if anomaly detection
    # was not performed.

    anomaly = state.get("anomaly_result") or {}

    # Human review is required if ANY of the
    # following conditions is true:
    #
    # 1. The LLM recommends human review.
    # 2. The LLM fails the investigation.
    # 3. The LLM identifies validation issues.
    # 4. XGBoost classifies the risk as Medium or High.
    # 5. Isolation Forest identifies an anomaly.
    #
    # These are predefined business rules.
    #
    # The LLM cannot override a deterministic
    # human review requirement.

    human_review = (
        review.human_review_required
        or not review.passed
        or bool(review.issues)
        or (risk or {}).get("risk_level") in ["Medium", "High"]
        or anomaly.get("is_anomaly", False)
    )


    # -----------------------------------------------------
    # 15. Determine the final validation status
    # -----------------------------------------------------

    # Validation passes only when:
    #
    # 1. The LLM returns passed=True.
    # 2. The issues list is empty.
    #
    # This prevents an inconsistent response such as:
    #
    # passed = True
    # issues = ["Fabricated claim information"]

    passed = review.passed and not review.issues


    # -----------------------------------------------------
    # 16. Return updates to the shared state
    # -----------------------------------------------------

    return {

        # Final validation decision.
        "validation_passed": passed,

        # Combine the evaluator's feedback
        # with any identified issues.
        #
        # strip() removes unnecessary whitespace.

        "validation_feedback": (
            review.feedback + " " + "; ".join(review.issues)
        ).strip(),

        # Store the updated validation attempt count.
        "validation_attempts": attempts,

        # Store the final human review requirement.
        "human_review_required": human_review,

        # Append the validation outcome to the
        # cumulative execution history.

        "execution_log": [
            f"Validation attempt {attempts}: "
            f"{'Passed' if passed else 'Failed'}"
        ]
    }


# ---------------------------------------------------------
# 17. Test the Validation Agent independently
# ---------------------------------------------------------

if __name__ == "__main__":

    # Construct a test investigation state manually.
    #
    # This allows us to test the Validation Agent
    # without executing XGBoost, Isolation Forest,
    # or the entire multi-agent workflow.
    #
    # This example represents a risk-only investigation.

    state = {
        "claim_id": "CLM-000001",
        "question": "Assess the fraud risk of this claim.",

        # Only the Risk Agent was required.
        "required_agents": ["risk_agent"],

        # The Risk Agent completed its work.
        "completed_agents": ["risk_agent"],

        # Example structured model output.
        "risk_result": {
            "claim_id": "CLM-000001",
            "risk_score": 0.3138,
            "risk_level": "Low",
            "model": "XGBoost"
        },

        # Example LLM-generated interpretation.
        "risk_analysis": (
            "The claim has a low risk score of 0.3138. "
            "This is not a calibrated fraud probability. "
            "The assessment uses synthetic data and "
            "does not establish fraud."
        )
    }

    # Execute the Validation Agent directly.
    result = validation_agent(state)

    # Display all returned state updates.
    print("\n--- VALIDATION RESULT ---")

    for key, value in result.items():
        print(f"{key}: {value}")