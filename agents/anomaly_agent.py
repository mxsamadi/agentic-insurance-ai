from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Import the shared state structure used by all agents.
from workflows.state import InvestigationState

# Import the tool that executes the trained
# Isolation Forest model.
from tools.anomaly_tools import detect_claim_anomaly


# ---------------------------------------------------------
# 1. Configure the environment
# ---------------------------------------------------------

# Identify the root directory of the project.
ROOT = Path(__file__).resolve().parents[1]

# Load the OpenAI API key from the .env file.
load_dotenv(ROOT / ".env")


# ---------------------------------------------------------
# 2. Initialize the LLM
# ---------------------------------------------------------

# The LLM interprets anomaly detection results.
#
# It does not calculate anomaly scores or determine
# whether a claim is statistically unusual.
#
# Those responsibilities belong to Isolation Forest.

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# ---------------------------------------------------------
# 3. Define the specialized Anomaly Agent
# ---------------------------------------------------------

# This function acts as a node in our LangGraph workflow.
#
# It receives the shared investigation state and
# returns updates to that state.
#
# The Supervisor Agent determines when this agent
# should execute.

def anomaly_agent(state: InvestigationState) -> dict:
    """Detect and interpret unusual claim characteristics."""

    # Retrieve the claim ID from the shared state.
    claim_id = state["claim_id"]


    # -----------------------------------------------------
    # 4. Execute the Isolation Forest tool
    # -----------------------------------------------------

    # The anomaly detection tool:
    #
    # 1. Retrieves the insurance claim.
    # 2. Prepares the model features.
    # 3. Loads the trained Isolation Forest pipeline.
    # 4. Calculates the anomaly score.
    # 5. Determines whether the claim is unusual.
    # 6. Returns structured results.
    #
    # The tool is explicitly selected in Python.
    # The LLM is not involved in this decision.
    #
    # This step does not consume OpenAI API tokens.

    result = detect_claim_anomaly.invoke(
        {"claim_id": claim_id}
    )


    # -----------------------------------------------------
    # 5. Handle tool errors
    # -----------------------------------------------------

    # Check whether the tool returned an error.
    #
    # If an error exists, stop the agent before
    # making an unnecessary OpenAI API call.
    #
    # Return the error to the shared state so the
    # Supervisor and Validation Agents can handle it.
    #
    # The errors and execution_log fields accumulate
    # entries using operator.add reducers.
    #
    # The agent is not marked as completed.

    if "error" in result:
        return {
            "anomaly_result": result,
            "errors": [result["error"]],
            "execution_log": ["Anomaly Agent failed"]
        }


    # -----------------------------------------------------
    # 6. Construct the LLM prompt
    # -----------------------------------------------------

    # Insert the actual Isolation Forest results
    # into the prompt using an f-string.
    #
    # The LLM receives structured information such as:
    #
    # - claim_id
    # - anomaly_score
    # - is_anomaly
    # - anomaly_status
    # - model name
    #
    # The prompt instructs the LLM to interpret
    # these results and recommend further actions.
    #
    # IMPORTANT:
    #
    # An anomaly score measures unusualness.
    # It is not a probability of fraud.
    #
    # Isolation Forest identifies unusual observations,
    # but our tool does not provide feature-level
    # explanations of why an observation is unusual.
    #
    # Therefore, we explicitly instruct the LLM
    # not to invent such explanations.

    prompt = f"""
    You are a specialized insurance anomaly detection agent.

    Analyze the following Isolation Forest results:

    {result}

    Provide:
    1. A summary of the anomaly detection results.
    2. An interpretation of the anomaly score and status.
    3. A recommendation for further investigation.

    Rules:
    - Do not invent information.
    - An anomaly does not necessarily indicate fraud.
    - The anomaly score is not a fraud probability.
    - Do not invent feature-level explanations.
    - Do not recommend automatic claim denial.
    - Clearly mention that the data is synthetic.
    """


    # -----------------------------------------------------
    # 7. Generate the natural language analysis
    # -----------------------------------------------------

    # Send the prompt to GPT-4.1-mini.
    #
    # This step consumes OpenAI API tokens.
    #
    # The LLM interprets the existing model results
    # rather than generating new anomaly scores.
    #
    # response.content contains the generated analysis.

    response = llm.invoke(prompt)


    # -----------------------------------------------------
    # 8. Return updates to the shared LangGraph state
    # -----------------------------------------------------

    # LangGraph merges these returned fields into
    # the existing investigation state.
    #
    # Structured model results and LLM-generated
    # interpretations are stored separately.
    #
    # This allows downstream agents to access the
    # original evidence and validate the interpretation.

    return {

        # Preserve the original Isolation Forest results.
        "anomaly_result": result,

        # Store the LLM-generated interpretation.
        "anomaly_analysis": response.content,

        # Mark the Anomaly Agent as completed.
        #
        # operator.add appends this agent to the
        # existing completed_agents list.
        "completed_agents": ["anomaly_agent"],

        # Append an event to the execution history.
        "execution_log": [
            f"Anomaly Agent completed assessment for {claim_id}"
        ]
    }


# ---------------------------------------------------------
# 9. Test the Anomaly Agent independently
# ---------------------------------------------------------

# This block executes when the file is run as
# a standalone module rather than imported.

if __name__ == "__main__":

    # Create a minimal investigation state for testing.
    #
    # We do not need to execute the entire multi-agent
    # workflow to test this individual component.

    state = {
        "claim_id": "CLM-000001",
        "question": "Identify unusual claim characteristics."
    }

    # Execute the Anomaly Agent directly.
    #
    # The returned dictionary contains state updates,
    # not the complete merged LangGraph state.

    result = anomaly_agent(state)


    # -----------------------------------------------------
    # 10. Display the original model results
    # -----------------------------------------------------

    print("\n--- ANOMALY MODEL RESULT ---")
    print(result["anomaly_result"])


    # -----------------------------------------------------
    # 11. Display the LLM-generated analysis
    # -----------------------------------------------------

    # Use .get() because anomaly_analysis may not
    # exist if the tool returned an error.

    print("\n--- AI ANOMALY ANALYSIS ---")
    print(result.get("anomaly_analysis", "Analysis unavailable"))


    # -----------------------------------------------------
    # 12. Display the execution history
    # -----------------------------------------------------

    print("\n--- EXECUTION LOG ---")
    print(result["execution_log"])