# TestClient allows us to send simulated HTTP requests
# to our FastAPI application without starting Uvicorn.
from fastapi.testclient import TestClient

# patch temporarily replaces a real function with
# a mock object during testing.
from unittest.mock import patch

# Import our FastAPI application.
from api import app


# Create a test client connected to our application.
# Requests are processed in-process without requiring
# a separately running HTTP server.
client = TestClient(app)


# ---------------------------------------------------------
# 1. Test the home endpoint
# ---------------------------------------------------------

# pytest automatically discovers functions whose
# names begin with "test_".

def test_home():

    # Send a GET request to the root endpoint.
    response = client.get("/")

    # Verify that the request was successful.
    assert response.status_code == 200

    # Convert the JSON response into a Python dictionary
    # and verify the application version.
    assert response.json()["version"] == "1.0.0"


# ---------------------------------------------------------
# 2. Test the health endpoint
# ---------------------------------------------------------

def test_health():

    # Send a GET request to the health endpoint.
    response = client.get("/health")

    # Verify that the API responds successfully.
    assert response.status_code == 200

    # Verify the expected health status.
    # This does not test the health of the ML models,
    # ChromaDB, or OpenAI API.
    assert response.json()["status"] == "healthy"


# ---------------------------------------------------------
# 3. Test a request without a claim ID
# ---------------------------------------------------------

def test_missing_claim_id():

    # Send a POST request containing a question
    # without a valid claim ID.
    #
    # json= automatically serializes the Python
    # dictionary into a JSON request body.

    response = client.post(
        "/investigate",
        json={"question": "Investigate an insurance claim."}
    )

    # The API should reject the request before
    # executing the investigation workflow.
    #
    # HTTP 400 = Bad Request.

    assert response.status_code == 400


# ---------------------------------------------------------
# 4. Test a request containing multiple claim IDs
# ---------------------------------------------------------

def test_multiple_claim_ids():

    # Our workflow supports only one distinct claim
    # per investigation request.

    response = client.post(
        "/investigate",
        json={
            "question": (
                "Investigate CLM-000001 and CLM-000002."
            )
        }
    )

    # Verify that multiple distinct claim IDs
    # are rejected by our API.

    assert response.status_code == 400


# ---------------------------------------------------------
# 5. Test an empty question
# ---------------------------------------------------------

def test_empty_question():

    # Submit an empty question.
    #
    # Our InvestigationRequest schema requires
    # a minimum question length of 10 characters.

    response = client.post(
        "/investigate",
        json={"question": ""}
    )

    # FastAPI automatically returns HTTP 422
    # when request schema validation fails.
    #
    # The investigate() function is not executed.

    assert response.status_code == 422


# ---------------------------------------------------------
# 6. Test a successful investigation
# ---------------------------------------------------------

def test_successful_investigation():

    # Create a simulated workflow result.
    #
    # This dictionary represents the expected output
    # of a successful risk assessment.
    #
    # We are not actually running XGBoost, LangGraph,
    # or the LLM agents in this test.

    mock_result = {
        "claim_id": "CLM-000001",
        "risk_result": {
            "risk_score": 0.3138,
            "risk_level": "Low"
        },
        "required_agents": ["risk_agent"],
        "completed_agents": ["risk_agent"],
        "validation_passed": True,
        "human_review_required": False,
        "final_report": "Synthetic claim risk assessment.",
        "execution_log": ["Risk Agent completed"]
    }

    # Temporarily replace run_workflow inside api.py.
    #
    # return_value specifies what the mocked function
    # should return whenever it is called.
    #
    # We patch "api.run_workflow" because that is where
    # the API looks up the imported function.
    #
    # The original function is restored automatically
    # after leaving the with block.

    with patch(
        "api.run_workflow",
        return_value=mock_result
    ):

        # Send a valid investigation request.
        #
        # The API calls the mocked workflow instead
        # of executing the real multi-agent system.

        response = client.post(
            "/investigate",
            json={
                "question": (
                    "Assess fraud risk for CLM-000001."
                )
            }
        )

    # Verify that the HTTP request was successful.
    assert response.status_code == 200

    # Convert the JSON response into a Python dictionary.
    data = response.json()

    # Verify that the API returns the correct claim ID.
    assert data["claim_id"] == "CLM-000001"

    # Verify that validation success produces
    # a completed investigation status.
    assert data["status"] == "completed"

    # Verify the Boolean validation status.
    assert data["validation_passed"] is True

    # Verify that the API exposes the expected risk score.
    assert data["risk_score"] == 0.3138


# ---------------------------------------------------------
# 7. Test failed validation and safe result withholding
# ---------------------------------------------------------

def test_failed_validation():

    # Simulate a workflow that generated a risk score
    # but failed the validation stage.
    #
    # The API must not expose the unvalidated score
    # or internal investigation report.

    mock_result = {
        "claim_id": "CLM-000001",
        "risk_result": {
            "risk_score": 0.95,
            "risk_level": "High"
        },
        "required_agents": ["risk_agent"],
        "completed_agents": ["risk_agent"],
        "validation_passed": False,
        "human_review_required": True,
        "final_report": "Unvalidated internal analysis.",
        "execution_log": ["Validation failed"]
    }

    # Replace the real workflow with the simulated
    # failed-validation result.

    with patch(
        "api.run_workflow",
        return_value=mock_result
    ):

        response = client.post(
            "/investigate",
            json={
                "question": (
                    "Assess fraud risk for CLM-000001."
                )
            }
        )

    # HTTP 200 indicates that the API successfully
    # processed the request.
    #
    # It does not mean the investigation passed validation.

    assert response.status_code == 200

    data = response.json()

    # Verify that the investigation is withheld.
    assert data["status"] == "withheld"

    # Verify that validation failure is communicated.
    assert data["validation_passed"] is False

    # Verify that human review is required.
    assert data["human_review_required"] is True

    # Verify that unvalidated results are not exposed.
    #
    # Even though the mocked workflow generated
    # a risk score of 0.95, the API must return None.
    #
    # Python None becomes null in JSON.

    assert data["risk_score"] is None
    assert data["risk_level"] is None

    # Verify that no retrieved sources are exposed.
    assert data["sources"] == []

    # Verify that the internal unvalidated report
    # is not included in the public final report.

    assert "Unvalidated internal analysis" not in data["final_report"]


# ---------------------------------------------------------
# 8. Test unexpected internal server errors
# ---------------------------------------------------------

def test_internal_server_error():

    # Instead of returning a dictionary, configure
    # the mocked workflow to raise a RuntimeError.
    #
    # side_effect allows us to simulate exceptions
    # and other function behaviors.
    #
    # This tests how the API handles unexpected
    # internal failures.

    with patch(
        "api.run_workflow",
        side_effect=RuntimeError("Simulated failure")
    ):

        response = client.post(
            "/investigate",
            json={
                "question": (
                    "Assess fraud risk for CLM-000001."
                )
            }
        )

    # Verify that the API returns HTTP 500.
    #
    # HTTP 500 = Internal Server Error.

    assert response.status_code == 500

    # Verify that the API returns a generic error message
    # instead of exposing the internal exception details.

    assert response.json()["detail"] == (
        "Investigation service failed."
    )