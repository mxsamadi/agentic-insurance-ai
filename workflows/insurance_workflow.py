# StateGraph: Builds a workflow with shared state.
# START: Represents the entry point of the workflow.
# END: Represents the termination point of the workflow.
from langgraph.graph import StateGraph, START, END

# Regular expressions for extracting claim IDs
# from natural language requests.
import re

# Import the shared state structure.
from workflows.state import InvestigationState

# Import all five agents participating in the workflow.
from agents.supervisor_agent import supervisor_agent
from agents.risk_agent import risk_agent
from agents.anomaly_agent import anomaly_agent
from agents.investigation_agent import investigation_agent
from agents.validation_agent import validation_agent


# ---------------------------------------------------------
# 1. Define a reusable exception-handling wrapper
# ---------------------------------------------------------

# safe_node() is a higher-order function.
#
# It receives an agent function and its display name
# and returns another function that executes the agent
# with exception handling.
#
# This avoids implementing the same try-except logic
# separately inside every agent.

def safe_node(agent, name):
    """Handle agent execution failures."""

    # This inner function remembers the agent and name
    # supplied to safe_node().
    #
    # This Python concept is known as a closure.

    def execute(state):

        try:

            # Execute the original agent using
            # the current shared state.
            #
            # If successful, return its state updates.

            return agent(state)

        except Exception as error:

            # If the agent raises an exception,
            # convert the failure into state updates.
            #
            # Examples:
            # - OpenAI API failure
            # - Missing model file
            # - Invalid structured LLM output
            # - Unexpected data processing error
            #
            # type(error).__name__ retrieves the
            # exception class name rather than exposing
            # the complete exception message.

            return {
                "errors": [
                    f"{name} failed: {type(error).__name__}"
                ],

                # Append the failure to the execution log.
                "execution_log": [
                    f"{name} execution failed"
                ],

                # Prevent the investigation from being
                # treated as successfully validated.
                "validation_passed": False,

                # Flag the failed investigation
                # for human review.
                "human_review_required": True
            }

    # Return the protected function without executing it.
    return execute


# ---------------------------------------------------------
# 2. Define conditional routing
# ---------------------------------------------------------

# This function determines which graph node
# should execute after the Supervisor Agent.
#
# It does not call an LLM.
#
# It reads the routing decision from the shared state.

def route_supervisor(state: InvestigationState) -> str:
    """Determine which agent executes next."""

    # If any agent has encountered an error,
    # override normal routing and proceed to validation.
    #
    # This provides an additional deterministic safeguard.

    if state.get("errors"):
        return "validation_agent"

    # Otherwise, follow the Supervisor Agent's decision.
    #
    # Possible values:
    #
    # risk_agent
    # anomaly_agent
    # investigation_agent
    # validation_agent

    return state["next_agent"]


# ---------------------------------------------------------
# 3. Define the final report generation function
# ---------------------------------------------------------

# This function assembles the final investigation report.
#
# It is a regular Python function, not an LLM-based agent.
#
# We intentionally avoid another LLM call because the
# specialized agents have already generated their analyses.
#
# Python combines the available content into a
# consistent report format.

def generate_report(state: InvestigationState) -> dict:
    """Generate the final report from validated results."""

    claim_id = state["claim_id"]


    # -----------------------------------------------------
    # 4. Handle failed investigations
    # -----------------------------------------------------

    # Check whether the Validation Agent approved
    # the investigation.
    #
    # If validation_passed is missing, default to False.
    #
    # This is an example of fail-closed behavior:
    # the system does not assume that an unvalidated
    # investigation is safe to release.

    if not state.get("validation_passed", False):

        # Generate a restricted failure report.
        #
        # Do not include the specialized agents'
        # original analysis sections.
        #
        # Instead, explain that validation failed
        # and provide available diagnostic information.
        #
        # Validation feedback itself is not separately
        # validated in this implementation.

        report = (
            f"INVESTIGATION REPORT: {claim_id}\n\n"
            "Status: Validation failed.\n"
            "Human review required.\n\n"
            f"Validation feedback: "
            f"{state.get('validation_feedback', 'Unavailable')}\n\n"
            f"Errors: {state.get('errors', [])}\n\n"
            "No automated claim decision has been made."
        )

        # Return the restricted report and ensure
        # that human review is required.

        return {
            "final_report": report,
            "human_review_required": True,
            "execution_log": [
                "Unvalidated results withheld"
            ]
        }


    # -----------------------------------------------------
    # 5. Initialize a successfully validated report
    # -----------------------------------------------------

    # Store report sections in a list.
    #
    # Additional sections will be appended depending
    # on which specialized agents were executed.

    sections = [
        f"INVESTIGATION REPORT: {claim_id}",
        "Status: Validation passed"
    ]


    # -----------------------------------------------------
    # 6. Map state fields to report headings
    # -----------------------------------------------------

    # Each specialized agent stores its generated
    # analysis in a separate shared state field.
    #
    # This dictionary maps those fields to readable
    # section headings.

    analyses = {
        "risk_analysis": "RISK ASSESSMENT",
        "anomaly_analysis": "ANOMALY DETECTION",
        "investigation_analysis": "CLAIM INVESTIGATION"
    }


    # -----------------------------------------------------
    # 7. Include available agent analyses
    # -----------------------------------------------------

    # Iterate through each state field and its
    # corresponding report heading.
    #
    # Only include analyses that actually exist
    # and contain a truthy value.
    #
    # For example, a risk-only investigation
    # should not include empty anomaly or
    # investigation sections.

    for key, heading in analyses.items():

        if state.get(key):
            sections.append(
                f"{heading}\n{state[key]}"
            )


    # -----------------------------------------------------
    # 8. Include validation feedback
    # -----------------------------------------------------

    # Add the feedback produced by the Validation Agent.
    #
    # This provides transparency about the
    # validation outcome.

    sections.append(
        "VALIDATION FEEDBACK\n"
        + state.get("validation_feedback", "")
    )


    # -----------------------------------------------------
    # 9. Include the human review requirement
    # -----------------------------------------------------

    # Validation passing does not necessarily mean
    # that human review is unnecessary.
    #
    # A correctly generated High-risk investigation
    # may pass validation while still requiring
    # human review.

    sections.append(
        "HUMAN REVIEW FLAG: "
        + (
            "Required"
            if state.get("human_review_required")
            else "Not triggered"
        )
    )


    # -----------------------------------------------------
    # 10. Add a standard responsible AI disclaimer
    # -----------------------------------------------------

    # This disclaimer is generated deterministically.
    #
    # We do not depend on an LLM to remember
    # to include these important limitations.

    sections.append(
        "DISCLAIMER\n"
        "This report uses synthetic insurance data. "
        "Risk scores and anomalies are not proof of fraud. "
        "No automated claim decision has been made."
    )


    # -----------------------------------------------------
    # 11. Assemble the final report
    # -----------------------------------------------------

    # Join all report sections using two newline
    # characters to create readable spacing.
    #
    # Return the final report as a state update.

    return {
        "final_report": "\n\n".join(sections),
        "execution_log": ["Final report generated"]
    }


# =========================================================
# PHASE 2: BUILD THE LANGGRAPH WORKFLOW
# =========================================================


# ---------------------------------------------------------
# 12. Initialize the graph
# ---------------------------------------------------------

# StateGraph creates a graph-based workflow.
#
# InvestigationState defines the shared data structure
# available to the graph's nodes.
#
# LangGraph also reads the reducer definitions from
# InvestigationState, such as operator.add for logs.

workflow = StateGraph(InvestigationState)


# ---------------------------------------------------------
# 13. Register executable graph nodes
# ---------------------------------------------------------

# add_node() registers a named function in the graph.
#
# First argument:
#     Unique node name.
#
# Second argument:
#     Function that executes when the node is visited.
#
# Each agent is wrapped with safe_node() to handle
# unexpected execution failures.


# Supervisor Agent:
# Plans the investigation and selects the next agent.

workflow.add_node(
    "supervisor_agent",
    safe_node(supervisor_agent, "Supervisor Agent")
)


# Risk Agent:
# Executes XGBoost and interprets the risk results.

workflow.add_node(
    "risk_agent",
    safe_node(risk_agent, "Risk Agent")
)


# Anomaly Agent:
# Executes Isolation Forest and interprets its results.

workflow.add_node(
    "anomaly_agent",
    safe_node(anomaly_agent, "Anomaly Agent")
)


# Investigation Agent:
# Retrieves claim details, applies business rules,
# retrieves guidelines through RAG, and generates analysis.

workflow.add_node(
    "investigation_agent",
    safe_node(investigation_agent, "Investigation Agent")
)


# Validation Agent:
# Performs deterministic and LLM-based validation.

workflow.add_node(
    "validation_agent",
    safe_node(validation_agent, "Validation Agent")
)


# Report generation:
# Assembles the final investigation report.
#
# This is a deterministic Python node.
#
# Unlike the five agents above, this function
# is not wrapped with safe_node().

workflow.add_node("generate_report", generate_report)


# ---------------------------------------------------------
# 14. Define the workflow entry point
# ---------------------------------------------------------

# Every investigation begins with the Supervisor Agent.
#
# START is a special LangGraph marker representing
# the beginning of graph execution.

workflow.add_edge(START, "supervisor_agent")


# ---------------------------------------------------------
# 15. Define conditional edges
# ---------------------------------------------------------

# Unlike a regular edge, a conditional edge allows
# the next node to depend on the current shared state.
#
# After the Supervisor Agent executes, LangGraph calls
# route_supervisor().
#
# The returned string is mapped to the corresponding
# graph node using the dictionary below.
#
# Example:
#
# route_supervisor(state) returns "risk_agent"
#
# LangGraph executes the node named "risk_agent".
#
# The LLM influences routing through the initial plan,
# while Python and LangGraph control the actual transitions.

workflow.add_conditional_edges(
    "supervisor_agent",
    route_supervisor,
    {
        "risk_agent": "risk_agent",
        "anomaly_agent": "anomaly_agent",
        "investigation_agent": "investigation_agent",
        "validation_agent": "validation_agent"
    }
)


# ---------------------------------------------------------
# 16. Return control to the Supervisor Agent
# ---------------------------------------------------------

# After each specialized agent completes its work,
# control returns to the Supervisor Agent.
#
# The supervisor examines:
#
# - Required agents
# - Completed agents
# - Existing errors
#
# It then determines the next unfinished task
# or routes to validation.
#
# These edges create controlled execution cycles.

workflow.add_edge("risk_agent", "supervisor_agent")

workflow.add_edge("anomaly_agent", "supervisor_agent")

workflow.add_edge(
    "investigation_agent",
    "supervisor_agent"
)


# ---------------------------------------------------------
# 17. Generate the report after validation
# ---------------------------------------------------------

# After the Validation Agent executes,
# always proceed to the report generation node.
#
# generate_report() decides whether to produce
# a validated report or a restricted failure report.

workflow.add_edge(
    "validation_agent",
    "generate_report"
)


# ---------------------------------------------------------
# 18. Define the workflow termination point
# ---------------------------------------------------------

# Once the final report has been generated,
# terminate the graph execution.

workflow.add_edge("generate_report", END)


# ---------------------------------------------------------
# 19. Compile the graph
# ---------------------------------------------------------

# compile() converts the graph definition into
# an executable LangGraph application.
#
# Before compilation, workflow represents the
# graph builder containing nodes and edges.
#
# After compilation, insurance_workflow can be
# executed using invoke() or other supported methods.
#
# Compilation does not execute the investigation
# or make an OpenAI API call.

insurance_workflow = workflow.compile()


# =========================================================
# PHASE 3: EXECUTE THE COMPLETE WORKFLOW
# =========================================================


# ---------------------------------------------------------
# 20. Define the public workflow interface
# ---------------------------------------------------------

# This function provides a reusable entry point
# for other components of the platform.
#
# For example:
#
# - FastAPI
# - Streamlit
# - Evaluation scripts
# - Automated tests

def run_workflow(question: str) -> dict:
    """Execute the complete multi-agent workflow."""


    # -----------------------------------------------------
    # 21. Extract claim IDs from the user request
    # -----------------------------------------------------

    # Convert the question to uppercase so that
    # lowercase claim IDs can also be recognized.
    #
    # Regular expression:
    #
    # \b       = Word boundary
    # CLM-     = Required claim ID prefix
    # \d{6}    = Exactly six digit characters
    # \b       = Word boundary
    #
    # re.findall() returns all matching claim IDs.
    #
    # set() removes duplicate IDs.
    #
    # Example:
    #
    # "Compare risk and anomalies for clm-000001"
    #
    # Result:
    # {"CLM-000001"}
    #
    # This extraction is deterministic and does not
    # require an LLM.

    claim_ids = set(
        re.findall(
            r"\bCLM-\d{6}\b",
            question.upper()
        )
    )


    # -----------------------------------------------------
    # 22. Validate the number of claim IDs
    # -----------------------------------------------------

    # Our workflow supports one unique claim ID
    # per investigation.
    #
    # Reject requests containing:
    #
    # - No recognizable claim ID
    # - Multiple different claim IDs
    #
    # Repeating the same ID is acceptable because
    # set() removes duplicates.
    #
    # This checks the ID format, not whether the
    # claim actually exists in the dataset.

    if len(claim_ids) != 1:
        raise ValueError(
            "Please provide exactly one valid claim ID."
        )


    # -----------------------------------------------------
    # 23. Retrieve the unique claim ID
    # -----------------------------------------------------

    # iter() creates an iterator over the set.
    #
    # next() retrieves its first element.
    #
    # Since we have already confirmed that the set
    # contains exactly one element, this is safe.

    claim_id = next(iter(claim_ids))


    # -----------------------------------------------------
    # 24. Initialize the shared investigation state
    # -----------------------------------------------------

    # Every investigation begins with a new state.
    #
    # No specialized agents have completed their work.
    # No investigation plan has been created.
    # No validation has been performed.
    #
    # Model results and generated analyses are added
    # later as agents execute.
    #
    # Empty lists initialize the cumulative fields
    # defined with operator.add in InvestigationState.

    initial_state = {

        # Original natural language request.
        "question": question,

        # Extracted claim identifier.
        "claim_id": claim_id,

        # Execution tracking.
        "completed_agents": [],
        "required_agents": [],
        "execution_log": [],
        "errors": [],

        # Initial validation status.
        "validation_attempts": 0,
        "validation_passed": False,

        # Initial human review status.
        "human_review_required": False
    }


    # -----------------------------------------------------
    # 25. Execute the compiled LangGraph workflow
    # -----------------------------------------------------

    # invoke() starts execution using initial_state.
    #
    # LangGraph automatically:
    #
    # 1. Executes the starting node.
    # 2. Merges returned state updates.
    # 3. Evaluates conditional routing.
    # 4. Executes subsequent nodes.
    # 5. Applies state reducers.
    # 6. Continues until END is reached.
    #
    # recursion_limit=25 limits the number of
    # LangGraph execution supersteps.
    #
    # This helps protect against uncontrolled cycles.
    #
    # It does not represent exactly 25 agent calls
    # or 25 OpenAI API requests.
    #
    # If the limit is exceeded, LangGraph raises
    # an exception.
    #
    # The returned result contains the final shared
    # state, including model results, analyses,
    # validation status, logs, and final report.

    return insurance_workflow.invoke(
        initial_state,
        config={"recursion_limit": 25}
    )


# =========================================================
# PHASE 4: TEST THE COMPLETE WORKFLOW
# =========================================================


if __name__ == "__main__":

    # Define a comprehensive investigation request.
    #
    # The Supervisor Agent should select all three
    # specialized agents for this request.

    question = (
        "Conduct a comprehensive fraud investigation "
        "for claim CLM-000001."
    )

    # Execute the complete multi-agent workflow.
    result = run_workflow(question)


    # -----------------------------------------------------
    # 26. Display the multi-agent execution history
    # -----------------------------------------------------

    # execution_log contains accumulated events
    # generated by all participating nodes.

    print("\n--- MULTI-AGENT EXECUTION TRACE ---")

    for entry in result["execution_log"]:
        print(entry)


    # -----------------------------------------------------
    # 27. Display the final investigation report
    # -----------------------------------------------------

    print("\n--- FINAL INVESTIGATION REPORT ---")
    print(result["final_report"])