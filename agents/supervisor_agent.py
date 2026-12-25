from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Pydantic allows us to define and validate
# the structure of the LLM's output.
from pydantic import BaseModel, Field

# Literal restricts a value to a predefined set
# of acceptable values during Pydantic validation.
from typing import Literal

# Import the shared state used by all agents.
from workflows.state import InvestigationState


# ---------------------------------------------------------
# 1. Configure the environment
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

# Load the OpenAI API key.
load_dotenv(ROOT / ".env")


# ---------------------------------------------------------
# 2. Initialize the LLM
# ---------------------------------------------------------

# The LLM is responsible for understanding the user's
# request and determining which specialized agents
# are required.
#
# It does not execute the specialized agents directly.

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# ---------------------------------------------------------
# 3. Define the structured planning output
# ---------------------------------------------------------

# BaseModel is a Pydantic class that allows us to
# define the expected structure of an object.
#
# Instead of receiving an unstructured text response,
# we want the LLM to return a structured investigation plan.
#
# Example:
#
# {
#     "required_agents": [
#         "risk_agent",
#         "anomaly_agent"
#     ],
#     "reasoning": "The user requested risk and anomaly assessments."
# }

class SupervisorPlan(BaseModel):

    # The LLM must return a list of agent names.
    #
    # Literal restricts each element to one of the
    # three predefined specialized agents.
    #
    # This prevents arbitrary agent names from passing
    # schema validation.
    #
    # However, this schema alone does not prevent
    # empty lists or duplicate agent names.

    required_agents: list[
        Literal[
            "risk_agent",
            "anomaly_agent",
            "investigation_agent"
        ]
    ] = Field(
        description="Specialized agents required for the task"
    )

    # Field(description=...) provides additional
    # information about the expected field.
    #
    # This description helps guide the LLM when
    # generating its structured response.

    # Store a brief LLM-generated justification
    # explaining why these agents were selected.
    #
    # This is a generated explanation, not access
    # to the LLM's internal reasoning process.

    reasoning: str = Field(
        description="Brief justification for agent selection"
    )


# ---------------------------------------------------------
# 4. Configure structured LLM output
# ---------------------------------------------------------

# with_structured_output() configures the LLM to
# generate responses matching SupervisorPlan.
#
# Instead of manually parsing a text response,
# we receive a validated Pydantic object.
#
# We can access its fields directly:
#
# plan.required_agents
# plan.reasoning
#
# This makes the LLM's output easier and safer
# to integrate into a Python workflow.
#
# Schema validation does not guarantee that the
# selected agents are appropriate for the request.
#
# This line configures the model interface.
# It does not execute an OpenAI API request.

planner = llm.with_structured_output(SupervisorPlan)


# ---------------------------------------------------------
# 5. Define the Supervisor Agent
# ---------------------------------------------------------

# The supervisor acts as a coordination node
# in our LangGraph workflow.
#
# Its responsibilities include:
#
# 1. Understanding the user's request.
# 2. Creating an investigation plan.
# 3. Selecting the next specialized agent.
# 4. Tracking completed agents.
# 5. Handling workflow errors.
# 6. Routing to the Validation Agent.

def supervisor_agent(state: InvestigationState) -> dict:
    """Plan and coordinate the investigation."""

    # Retrieve the original user request and claim ID.
    question = state["question"]
    claim_id = state["claim_id"]

    # Retrieve agents that have already completed
    # their assigned tasks.
    #
    # If the field does not exist, use an empty list.
    completed = state.get("completed_agents", [])

    # Retrieve the investigation plan if one
    # has already been created.
    required = state.get("required_agents", [])


    # -----------------------------------------------------
    # 6. Check for errors
    # -----------------------------------------------------

    # Before delegating another task, check whether
    # any previous agent encountered an error.
    #
    # If errors exist, stop further delegation and
    # route directly to the Validation Agent.
    #
    # This prevents the workflow from continuing
    # normally with potentially incomplete evidence.
    #
    # No additional LLM planning call is made here.

    if state.get("errors"):
        return {
            "next_agent": "validation_agent",
            "execution_log": [
                "Supervisor detected an error"
            ]
        }


    # -----------------------------------------------------
    # 7. Create the initial investigation plan
    # -----------------------------------------------------

    # If required is empty, an investigation plan
    # has not yet been established.
    #
    # Only call the LLM when a new plan is needed.
    #
    # On subsequent supervisor visits, reuse the
    # existing plan stored in the shared state.
    #
    # This reduces API costs, latency, and the risk
    # of inconsistent planning decisions.

    if not required:

        # Provide the LLM with:
        #
        # - The original user request.
        # - The claim ID.
        # - Available specialized agents.
        # - Their responsibilities.
        # - Agent selection rules.
        #
        # The LLM interprets the user's intent and
        # selects the relevant agents.

        prompt = f"""
        You are the supervisor of an insurance
        fraud investigation system.

        User request:
        {question}

        Claim ID:
        {claim_id}

        Available agents:

        risk_agent:
        Calculates XGBoost fraud risk scores.

        anomaly_agent:
        Detects unusual claims using Isolation Forest.

        investigation_agent:
        Examines claim details and risk indicators.

        Select the agents necessary to answer the request.

        Rules:
        - For risk score requests, select risk_agent.
        - For anomaly requests, select anomaly_agent.
        - For claim details or risk indicators,
          select investigation_agent.
        - For comprehensive fraud investigations,
          select all three agents.
        - Select at least one agent.
        - Do not select duplicate agents.
        """

        # Execute the structured LLM planning request.
        #
        # This is the OpenAI API call made by the
        # Supervisor Agent.
        #
        # The returned plan is a SupervisorPlan object.

        plan = planner.invoke(prompt)


        # -------------------------------------------------
        # 8. Enforce a consistent execution order
        # -------------------------------------------------

        # Define a deterministic execution order.
        #
        # Risk Agent runs before Anomaly Agent.
        #
        # Investigation Agent runs last so that it
        # can access the results of both ML models
        # if those agents were selected.

        agent_order = [
            "risk_agent",
            "anomaly_agent",
            "investigation_agent"
        ]

        # Filter the predefined execution order
        # using the agents selected by the LLM.
        #
        # Example:
        #
        # LLM selection:
        # ["investigation_agent", "risk_agent"]
        #
        # Final execution order:
        # ["risk_agent", "investigation_agent"]
        #
        # This list comprehension also removes
        # duplicate agent selections because each
        # agent appears only once in agent_order.
        #
        # The LLM decides WHICH agents are required.
        # Python decides their execution ORDER.

        required = [
            agent for agent in agent_order
            if agent in plan.required_agents
        ]


        # -------------------------------------------------
        # 9. Apply a fallback planning strategy
        # -------------------------------------------------

        # If the LLM returns an empty agent list,
        # execute all three specialized agents.
        #
        # This prevents an empty investigation plan.
        #
        # .copy() creates a separate list rather
        # than referencing the original list.
        #
        # This fallback handles empty plans but
        # does not catch API or schema exceptions.

        if not required:
            required = agent_order.copy()


        # -------------------------------------------------
        # 10. Record the planning decision
        # -------------------------------------------------

        # Store the selected agents and the LLM's
        # generated justification in the execution log.
        #
        # This improves workflow transparency
        # and helps us debug routing decisions.

        planning_log = [
            f"Supervisor plan: {required}",
            f"Planning justification: {plan.reasoning}"
        ]

    else:

        # A plan already exists.
        #
        # Do not call the LLM again.
        # Do not duplicate the original planning log.

        planning_log = []


    # -----------------------------------------------------
    # 11. Identify unfinished tasks
    # -----------------------------------------------------

    # Compare required agents with completed agents.
    #
    # Example:
    #
    # required:
    # ["risk_agent", "anomaly_agent", "investigation_agent"]
    #
    # completed:
    # ["risk_agent"]
    #
    # remaining:
    # ["anomaly_agent", "investigation_agent"]
    #
    # This is deterministic Python logic.
    # No LLM call is needed.

    remaining = [
        agent for agent in required
        if agent not in completed
    ]


    # -----------------------------------------------------
    # 12. Delegate the next task
    # -----------------------------------------------------

    # If unfinished tasks remain, select the first
    # agent in the remaining list.
    #
    # This ensures sequential execution according
    # to our predefined execution order.

    if remaining:

        next_agent = remaining[0]

        # Return updates to the shared LangGraph state.
        #
        # required_agents:
        #     Preserve the investigation plan.
        #
        # next_agent:
        #     Identify the next workflow destination.
        #
        # execution_log:
        #     Record the delegation decision.
        #
        # The supervisor does not directly execute
        # the selected agent.
        #
        # LangGraph reads next_agent and uses
        # conditional routing to execute that node.

        return {
            "required_agents": required,
            "next_agent": next_agent,
            "execution_log": planning_log + [
                f"Supervisor delegated to {next_agent}"
            ]
        }


    # -----------------------------------------------------
    # 13. Route to the Validation Agent
    # -----------------------------------------------------

    # If remaining is empty, all required specialized
    # agents have completed their assigned tasks.
    #
    # Route the investigation to the Validation Agent
    # before generating the final report.
    #
    # Completing all tasks does not necessarily mean
    # that the generated analyses are accurate.
    #
    # The Validation Agent performs additional checks.

    return {
        "required_agents": required,
        "next_agent": "validation_agent",
        "execution_log": planning_log + [
            "All required agents completed. "
            "Routing to validation."
        ]
    }


# ---------------------------------------------------------
# 14. Test the Supervisor Agent independently
# ---------------------------------------------------------

if __name__ == "__main__":

    # Create an initial investigation state.
    #
    # The comprehensive investigation request
    # should cause the LLM to select all three agents.
    #
    # No specialized agents have completed their
    # work yet.

    state = {
        "claim_id": "CLM-000001",
        "question": (
            "Conduct a comprehensive fraud investigation "
            "for claim CLM-000001."
        ),
        "completed_agents": []
    }

    # Execute the supervisor independently.
    #
    # This generates a plan and selects the first agent.
    #
    # It does not execute the selected agent because
    # we are not running the complete LangGraph workflow.

    result = supervisor_agent(state)

    # Display the investigation plan.
    print("\n--- SUPERVISOR PLAN ---")
    print(result["required_agents"])

    # Display the next selected agent.
    print("\n--- NEXT AGENT ---")
    print(result["next_agent"])

    # Display planning and delegation events.
    print("\n--- EXECUTION LOG ---")
    print(result["execution_log"])