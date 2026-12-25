from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Import the shared state structure that allows
# specialized agents to exchange information.
from workflows.state import InvestigationState

# Import the tool that executes our trained XGBoost model.
from tools.risk_tools import assess_fraud_risk


# ---------------------------------------------------------
# 1. Configure the environment
# ---------------------------------------------------------

# Identify the project root directory.
ROOT = Path(__file__).resolve().parents[1]

# Load the OpenAI API key from the .env file.
load_dotenv(ROOT / ".env")


# ---------------------------------------------------------
# 2. Initialize the LLM
# ---------------------------------------------------------

# The LLM interprets the XGBoost results and generates
# investigation recommendations.
#
# It does not calculate the fraud risk score itself.
#
# temperature=0 reduces randomness in the generated
# responses but does not guarantee factual accuracy.

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# ---------------------------------------------------------
# 3. Define the specialized Risk Agent
# ---------------------------------------------------------

# This function acts as a node in our LangGraph workflow.
#
# Input:
#     Shared InvestigationState dictionary.
#
# Output:
#     Dictionary containing updates to the shared state.
#
# Unlike our single-agent implementation, this agent
# does not dynamically select its own tools.
#
# Its responsibility is predefined:
# assess and interpret insurance claim risk.
#
# The Supervisor Agent determines when this agent
# should execute.

def risk_agent(state: InvestigationState) -> dict:
    """Assess and interpret insurance claim risk."""

    # Retrieve the claim ID from the shared state.
    #
    # Example: "CLM-000001"

    claim_id = state["claim_id"]


    # -----------------------------------------------------
    # 4. Execute the XGBoost risk assessment tool
    # -----------------------------------------------------

    # assess_fraud_risk() performs the following steps:
    #
    # 1. Retrieves the insurance claim.
    # 2. Prepares the model features.
    # 3. Loads the trained XGBoost pipeline.
    # 4. Calculates the fraud risk score.
    # 5. Assigns a risk level.
    # 6. Returns structured results.
    #
    # Because the function was decorated with @tool,
    # we execute it using .invoke().
    #
    # This tool call is explicitly defined in Python.
    # The LLM is not involved in selecting or executing it.
    #
    # This step does not consume OpenAI API tokens.

    result = assess_fraud_risk.invoke(
        {"claim_id": claim_id}
    )


    # -----------------------------------------------------
    # 5. Handle tool errors
    # -----------------------------------------------------

    # Check whether the risk assessment tool returned
    # an error instead of valid model results.
    #
    # Example:
    #
    # {"error": "Claim CLM-999999 not found."}
    #
    # If an error occurs, stop the current agent
    # before calling the LLM.
    #
    # Return the error to the shared workflow state.
    #
    # The errors and execution_log fields use
    # operator.add reducers, so these entries are
    # appended to their existing lists.
    #
    # Notice that we do not add this agent to
    # completed_agents when the tool returns an error.

    if "error" in result:
        return {
            "risk_result": result,
            "errors": [result["error"]],
            "execution_log": ["Risk Agent failed"]
        }


    # -----------------------------------------------------
    # 6. Construct the LLM prompt
    # -----------------------------------------------------

    # Insert the structured XGBoost results into the prompt.
    #
    # The LLM receives the actual model output instead
    # of being asked to estimate fraud risk independently.
    #
    # The prompt specifies:
    #
    # - The LLM's specialized role.
    # - The evidence it should analyze.
    # - The expected response structure.
    # - Responsible AI restrictions.
    #
    # This is an example of grounding an LLM response
    # in structured machine learning output.
    #
    # Unlike our investigation_agent.py, this agent
    # does not retrieve external documents from ChromaDB.

    prompt = f"""
    You are a specialized insurance risk assessment agent.

    Analyze the following XGBoost model results:

    {result}

    Provide:
    1. A summary of the risk assessment.
    2. An interpretation of the risk score and level.
    3. A recommendation for further investigation.

    Rules:
    - Do not invent information.
    - The risk score is not a calibrated fraud probability.
    - Do not claim that fraud has occurred.
    - Do not recommend automatic claim denial.
    - Clearly mention that the data is synthetic.
    """


    # -----------------------------------------------------
    # 7. Generate the risk analysis
    # -----------------------------------------------------

    # Send the completed prompt to GPT-4.1-mini.
    #
    # This step requires an OpenAI API call and consumes
    # input and output tokens.
    #
    # The LLM interprets the supplied model results
    # and generates a natural language response.
    #
    # response is a LangChain AIMessage object.
    #
    # response.content contains the generated analysis.
    #
    # The LLM does not modify the original XGBoost score.

    response = llm.invoke(prompt)


    # -----------------------------------------------------
    # 8. Return updates to the shared LangGraph state
    # -----------------------------------------------------

    # Return a dictionary containing the new information
    # generated by this agent.
    #
    # When executed as a LangGraph node, the framework
    # merges these updates into the existing shared state.
    #
    # We do not need to return the entire state.

    return {

        # Preserve the original structured model results.
        #
        # These serve as evidence for downstream agents
        # and the validation process.

        "risk_result": result,

        # Store the LLM-generated interpretation separately
        # from the original model results.
        #
        # This allows the Validation Agent to compare
        # generated statements against factual model output.

        "risk_analysis": response.content,

        # Mark the Risk Agent as completed.
        #
        # LangGraph concatenates this list with the existing
        # completed_agents list using operator.add.
        #
        # The Supervisor Agent uses this information
        # to track investigation progress.

        "completed_agents": ["risk_agent"],

        # Record the completed assessment in the
        # cumulative execution history.

        "execution_log": [
            f"Risk Agent completed assessment for {claim_id}"
        ]
    }


# ---------------------------------------------------------
# 9. Test the Risk Agent independently
# ---------------------------------------------------------

# This block executes only when the file is run directly
# or as a Python module.
#
# It does not execute when imported by the workflow.

if __name__ == "__main__":

    # Create a minimal shared state for testing.
    #
    # total=False in InvestigationState allows other
    # state fields to be absent.
    #
    # We do not need to execute the Supervisor Agent
    # or the other specialized agents for this test.

    state = {
        "claim_id": "CLM-000001",
        "question": "Assess the fraud risk of this claim."
    }

    # Execute the Risk Agent directly.
    #
    # Because we are calling the function independently,
    # result contains the returned state updates rather
    # than the complete merged LangGraph state.

    result = risk_agent(state)


    # -----------------------------------------------------
    # 10. Display the original XGBoost model results
    # -----------------------------------------------------

    print("\n--- RISK MODEL RESULT ---")
    print(result["risk_result"])


    # -----------------------------------------------------
    # 11. Display the LLM-generated risk interpretation
    # -----------------------------------------------------

    # Use .get() because risk_analysis may not exist
    # if the risk assessment tool returned an error.

    print("\n--- AI RISK ANALYSIS ---")
    print(result.get("risk_analysis", "Analysis unavailable"))


    # -----------------------------------------------------
    # 12. Display the agent execution history
    # -----------------------------------------------------

    print("\n--- EXECUTION LOG ---")
    print(result["execution_log"])