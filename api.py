# FastAPI creates the API application.
# HTTPException returns HTTP error responses.
from fastapi import FastAPI, HTTPException

# Pydantic defines and validates request and response schemas.
from pydantic import BaseModel, Field

# Optional allows fields to contain None.
from typing import Optional

# Measure workflow execution time.
import time

# Regular expressions for extracting claim IDs.
import re

# Import our complete multi-agent investigation workflow.
from workflows.insurance_workflow import run_workflow


# ---------------------------------------------------------
# 1. Create the FastAPI application
# ---------------------------------------------------------

# Initialize the API application.
#
# title, description, and version are metadata displayed
# in the automatically generated API documentation.
#
# Creating this object does not start the HTTP server.
# Uvicorn is responsible for running the application.

app = FastAPI(
    title="Agentic AI Insurance Risk & Fraud Detection",
    description=(
        "Multi-agent insurance investigation platform "
        "powered by LangGraph, XGBoost, Isolation Forest, "
        "RAG, and AI guardrails."
    ),
    version="1.0.0"
)


# ---------------------------------------------------------
# 2. Define the API request schema
# ---------------------------------------------------------

# BaseModel defines the expected structure of incoming data.
#
# The client must submit a JSON object containing
# a field named "question".
#
# Example:
# {
#     "question": "Investigate CLM-000001."
# }
#
# Field() adds validation constraints.
#
# The question must contain between 10 and 2000 characters.
#
# If the incoming HTTP request violates these constraints,
# FastAPI automatically returns HTTP 422.

class InvestigationRequest(BaseModel):

    question: str = Field(
        min_length=10,
        max_length=2000
    )


# ---------------------------------------------------------
# 3. Define the API response schema
# ---------------------------------------------------------

# This class defines the structure of the API response.
#
# External applications receive predictable field names
# and data types regardless of the investigation performed.

class InvestigationResponse(BaseModel):

    # Claim identifier and investigation status.
    claim_id: str
    status: str

    # XGBoost fraud risk assessment.
    #
    # Optional fields can contain None when the
    # Risk Agent was not executed or validation failed.

    risk_score: Optional[float] = None
    risk_level: Optional[str] = None

    # Isolation Forest anomaly detection results.
    #
    # These fields can also contain None.

    anomaly_score: Optional[float] = None
    is_anomaly: Optional[bool] = None

    # Agents selected by the Supervisor Agent.
    selected_agents: list[str]

    # Agents that successfully completed their tasks.
    completed_agents: list[str]

    # Whether the investigation passed validation.
    validation_passed: bool

    # Whether the workflow flagged the investigation
    # for human review.
    human_review_required: bool

    # Metadata for retrieved RAG guideline sections.
    sources: list[dict]

    # Final investigation report.
    final_report: str

    # Workflow execution history.
    execution_log: list[str]

    # Workflow execution time in seconds.
    latency_seconds: float


# ---------------------------------------------------------
# 4. Define the home endpoint
# ---------------------------------------------------------

# @app.get("/") registers the home() function as
# an HTTP GET endpoint.
#
# When a client sends a GET request to the root URL,
# FastAPI executes this function.
#
# The returned Python dictionary is automatically
# serialized into a JSON response.

@app.get("/")
def home():

    return {
        "platform": "Agentic AI Insurance Platform",
        "version": "1.0.0",
        "documentation": "/docs",
        "data_type": "Synthetic insurance claims"
    }


# ---------------------------------------------------------
# 5. Define the health endpoint
# ---------------------------------------------------------

# A health endpoint allows external applications
# or monitoring systems to check whether the API
# is responding.
#
# This is a basic liveness check.
#
# It does not verify that the ML models, ChromaDB,
# or OpenAI API are functioning correctly.

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "Insurance Investigation API"
    }


# ---------------------------------------------------------
# 6. Define the investigation endpoint
# ---------------------------------------------------------

# @app.post() registers an HTTP POST endpoint.
#
# POST is used because the client submits a question
# that triggers investigation processing.
#
# response_model specifies the expected response schema.
#
# FastAPI uses InvestigationResponse to validate,
# serialize, and document the returned response.
#
# The request parameter is automatically constructed
# from the incoming JSON request body.

@app.post(
    "/investigate",
    response_model=InvestigationResponse
)
def investigate(request: InvestigationRequest):


    # -----------------------------------------------------
    # 7. Extract and validate the claim ID
    # -----------------------------------------------------

    # Convert the question to uppercase so that
    # lowercase claim IDs are also recognized.
    #
    # Regular expression:
    #
    # \b       = Word boundary
    # CLM-     = Required claim ID prefix
    # \d{6}    = Exactly six digits
    # \b       = Word boundary
    #
    # Example valid format:
    # CLM-000001
    #
    # re.findall() returns all matching claim IDs.
    #
    # set() removes duplicate IDs.
    # Therefore, mentioning the same claim twice
    # is acceptable.

    claim_ids = set(
        re.findall(
            r"\bCLM-\d{6}\b",
            request.question.upper()
        )
    )


    # Our workflow supports one distinct claim per request.
    #
    # Reject requests containing no recognized claim ID
    # or multiple distinct claim IDs.
    #
    # HTTP 400 means Bad Request.
    #
    # This checks the ID format and number of IDs,
    # not whether the claim actually exists.

    if len(claim_ids) != 1:

        raise HTTPException(
            status_code=400,
            detail="Provide exactly one valid claim ID."
        )


    # -----------------------------------------------------
    # 8. Start measuring execution time
    # -----------------------------------------------------

    start = time.perf_counter()


    # -----------------------------------------------------
    # 9. Execute the multi-agent workflow
    # -----------------------------------------------------

    try:

        # Pass the user's question to the LangGraph workflow.
        #
        # Depending on the question, the workflow may execute:
        #
        # - Supervisor Agent
        # - Risk Agent
        # - Anomaly Agent
        # - Investigation Agent
        # - Validation Agent
        # - Report generation
        #
        # The returned result contains the final workflow state.

        result = run_workflow(request.question)

        # Measure total workflow execution time.
        #
        # This excludes HTTP network overhead and
        # subsequent response construction.

        latency = time.perf_counter() - start


        # -------------------------------------------------
        # 10. Check investigation validation status
        # -------------------------------------------------

        # Default to False if the validation field is missing.
        #
        # This follows a fail-closed approach:
        # results should not be released unless validation
        # has explicitly passed.

        validated = result.get(
            "validation_passed", False
        )


        # -------------------------------------------------
        # 11. Control access to investigation results
        # -------------------------------------------------

        # Only expose model outputs and investigation
        # results if validation passed.
        #
        # If validation failed, use empty dictionaries.
        #
        # The "or {}" expression also handles None values
        # when a particular specialist agent was not executed.

        risk = (
            result.get("risk_result") or {}
            if validated else {}
        )

        anomaly = (
            result.get("anomaly_result") or {}
            if validated else {}
        )

        investigation = (
            result.get("investigation_result") or {}
            if validated else {}
        )


        # -------------------------------------------------
        # 12. Extract retrieved source metadata
        # -------------------------------------------------

        # Construct a list of retrieved guideline sources.
        #
        # Each source contains:
        #
        # citation:
        # Document ID and section number.
        #
        # title:
        # Guideline section title.
        #
        # similarity_score:
        # Semantic similarity between the retrieval query
        # and the guideline section.
        #
        # The similarity score is not a probability.
        #
        # These are retrieved sources, not necessarily
        # all sources actually cited in the final report.
        #
        # If validation failed, investigation is empty
        # and the sources list will also be empty.

        sources = [
            {
                "citation": item["citation"],
                "title": item["title"],
                "similarity_score": item["similarity_score"]
            }
            for item in investigation.get(
                "retrieved_guidelines", []
            )
        ]


        # -------------------------------------------------
        # 13. Construct the structured API response
        # -------------------------------------------------

        # Create an InvestigationResponse Pydantic object.
        #
        # FastAPI converts this object into JSON
        # when the function is accessed through HTTP.

        return InvestigationResponse(

            # Claim ID extracted by the workflow.
            claim_id=result["claim_id"],

            # Application-level investigation status.
            #
            # completed: Validation passed.
            # withheld: Validation failed.

            status=(
                "completed"
                if validated
                else "withheld"
            ),

            # XGBoost fraud risk assessment.
            #
            # dict.get() returns None if the key
            # does not exist in the dictionary.

            risk_score=risk.get("risk_score"),
            risk_level=risk.get("risk_level"),

            # Isolation Forest anomaly assessment.

            anomaly_score=anomaly.get("anomaly_score"),
            is_anomaly=anomaly.get("is_anomaly"),

            # Agents selected by the supervisor.

            selected_agents=result.get(
                "required_agents", []
            ),

            # Agents that completed their tasks.

            completed_agents=result.get(
                "completed_agents", []
            ),

            # Final validation status.

            validation_passed=validated,

            # Default to requiring human review
            # if the workflow does not provide this field.

            human_review_required=result.get(
                "human_review_required", True
            ),

            # Retrieved guideline metadata.

            sources=sources,


            # ---------------------------------------------
            # 14. Safely release the final report
            # ---------------------------------------------

            # If validation passed, return the actual report.
            #
            # Otherwise, return a generic failure message.
            #
            # This prevents rejected specialist analyses
            # and detailed validation feedback from being
            # exposed through the final_report field.

            final_report=(
                result["final_report"]
                if validated
                else "Validation failed. Human review required. "
                     "No automated claim decision has been made."
            ),


            # ---------------------------------------------
            # 15. Safely release the execution log
            # ---------------------------------------------

            # Execution logs can contain internal
            # workflow information.
            #
            # Return the full log only when validation passed.
            #
            # Otherwise, provide a generic status message.

            execution_log=(
                result.get("execution_log", [])
                if validated
                else ["Investigation withheld by validation"]
            ),

            # Round workflow execution time
            # to two decimal places.

            latency_seconds=round(latency, 2)
        )


    # -----------------------------------------------------
    # 16. Handle unexpected internal errors
    # -----------------------------------------------------

    # If the workflow or response construction raises
    # an exception, return HTTP 500.
    #
    # HTTP 500 means Internal Server Error.
    #
    # Return a generic error message instead of exposing
    # internal exception details, file paths, or stack traces.

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Investigation service failed."
        )