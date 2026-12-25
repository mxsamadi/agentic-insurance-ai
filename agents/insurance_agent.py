from pathlib import Path
from dotenv import load_dotenv

# LangChain interface for communicating with OpenAI LLMs.
from langchain_openai import ChatOpenAI

# LangChain function for creating an AI agent
# with built-in tool calling and execution capabilities.
from langchain.agents import create_agent

# Import our three previously developed analytical tools.
from tools.risk_tools import assess_fraud_risk
from tools.anomaly_tools import detect_claim_anomaly
from tools.investigation_tools import investigate_claim


# ---------------------------------------------------------
# 1. Load environment variables
# ---------------------------------------------------------

# Identify the root directory of the project.
ROOT = Path(__file__).resolve().parents[1]

# Load the OpenAI API key from the .env file.
# ChatOpenAI automatically reads OPENAI_API_KEY
# from the environment.
load_dotenv(ROOT / ".env")


# ---------------------------------------------------------
# 2. Initialize the large language model
# ---------------------------------------------------------

# The LLM acts as the reasoning and decision-making
# component of our agent.
#
# Its responsibilities include:
#
# - Understanding the user's request.
# - Determining which tools are needed.
# - Generating appropriate tool arguments.
# - Interpreting tool results.
# - Deciding whether additional tool calls are needed.
# - Generating the final response.
#
# temperature=0 reduces randomness but does not
# guarantee deterministic or accurate responses.

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# ---------------------------------------------------------
# 3. Register available tools
# ---------------------------------------------------------

# Provide the agent with the three analytical tools
# that we developed earlier.
#
# assess_fraud_risk:
#     Uses the trained XGBoost model.
#
# detect_claim_anomaly:
#     Uses the trained Isolation Forest model.
#
# investigate_claim:
#     Retrieves claim details and applies business rules.
#
# Each function was previously decorated with @tool.
#
# LangChain can therefore expose the following
# information about each tool to the LLM:
#
# - Tool name
# - Tool description (from the docstring)
# - Input parameters
# - Parameter types
#
# Registering these tools does not execute them.
# It makes them available for the LLM to select.

tools = [
    assess_fraud_risk,
    detect_claim_anomaly,
    investigate_claim
]


# ---------------------------------------------------------
# 4. Define the system prompt
# ---------------------------------------------------------

# The system prompt defines the agent's role,
# responsibilities, expected behavior, and restrictions.
#
# Unlike a user prompt, which changes with each request,
# the system prompt provides consistent instructions
# across investigations.
#
# We instruct the LLM to dynamically select tools
# rather than always executing all three.
#
# Examples:
#
# User: "What is the fraud risk of CLM-000001?"
# Expected tool: assess_fraud_risk
#
# User: "Is CLM-000001 unusual?"
# Expected tool: detect_claim_anomaly
#
# User: "What risk indicators are present?"
# Expected tool: investigate_claim
#
# User: "Conduct a comprehensive investigation."
# Expected tools: All three tools
#
# These are expected behaviors, not hard-coded
# execution requirements.
#
# The system prompt also provides responsible AI
# instructions to discourage hallucinations and
# inappropriate claim decisions.

SYSTEM_PROMPT = """
You are an insurance fraud investigation assistant.

Your responsibilities:
- Assess insurance claim risk.
- Identify unusual claim characteristics.
- Investigate potential risk indicators.
- Provide evidence-based recommendations.

Select the appropriate tools based on the user's request.

For a comprehensive investigation, use all three tools.

Rules:
- Never invent claim information or model scores.
- Use tool results as the source of factual information.
- Report tool errors honestly.
- Do not interpret uncalibrated scores as fraud probabilities.
- Distinguish anomalies from fraud.
- Never declare that a policyholder committed fraud.
- Never recommend automatic claim denial.
- Recommend human review when appropriate.
- Clearly state that the data is synthetic.
"""


# ---------------------------------------------------------
# 5. Create the AI agent
# ---------------------------------------------------------

# create_agent() combines three components:
#
# 1. LLM:
#    Understands requests and selects tools.
#
# 2. Tools:
#    Execute calculations and retrieve factual information.
#
# 3. System prompt:
#    Defines the agent's role and behavioral instructions.
#
# LangChain's create_agent() builds an agent runtime
# on top of LangGraph.
#
# It automatically manages the agent execution loop:
#
# Step 1: Send the user question and tool definitions
#         to the LLM.
#
# Step 2: The LLM either requests tool calls or
#         generates a final response.
#
# Step 3: If tools are requested, execute them.
#
# Step 4: Return tool results to the LLM.
#
# Step 5: The LLM determines whether more tools
#         are needed or whether it can answer.
#
# Step 6: Repeat until the LLM returns a response
#         without additional tool calls.
#
# We do not need to manually implement this loop.
#
# This is the main difference between create_agent()
# and directly calling llm.invoke(prompt).

insurance_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)


# ---------------------------------------------------------
# 6. Define a function to execute investigations
# ---------------------------------------------------------

# This function provides a reusable interface for
# interacting with the insurance agent.
#
# Input:
#     A natural language question.
#
# Expected output:
#     The final investigation response as text.

def run_investigation(question: str) -> str:
    """Execute an insurance investigation."""


    # -----------------------------------------------------
    # 7. Invoke the agent
    # -----------------------------------------------------

    # The agent accepts a dictionary containing
    # a list of conversation messages.
    #
    # Each message includes:
    #
    # role:
    #     Identifies who generated the message.
    #
    # content:
    #     Contains the actual message text.
    #
    # Here, we provide one user message containing
    # the investigation question.
    #
    # The agent automatically handles subsequent
    # LLM messages, tool calls, and tool responses.
    #
    # recursion_limit=20 limits the number of
    # LangGraph execution supersteps.
    #
    # This helps prevent excessively long or
    # uncontrolled agent execution loops.
    #
    # It does NOT mean exactly 20 tool calls
    # or exactly 20 OpenAI API requests.
    #
    # If the limit is exceeded, the workflow
    # raises an exception.

    result = insurance_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config={"recursion_limit": 20}
    )


    # -----------------------------------------------------
    # 8. Display the agent execution history
    # -----------------------------------------------------

    # The returned result contains the agent's final state,
    # including the accumulated conversation messages.
    #
    # These messages may include:
    #
    # HumanMessage:
    #     The original user question.
    #
    # AIMessage:
    #     An LLM response or requested tool calls.
    #
    # ToolMessage:
    #     Results returned by an executed tool.
    #
    # Final AIMessage:
    #     The generated investigation report.
    #
    # Inspecting these messages allows us to understand
    # which tools were selected and executed.

    print("\n--- AGENT EXECUTION TRACE ---")

    for message in result["messages"]:


        # -------------------------------------------------
        # 9. Identify LLM-generated tool calls
        # -------------------------------------------------

        # getattr() retrieves an object's attribute.
        #
        # getattr(message, "tool_calls", None)
        #
        # means:
        #
        # Retrieve message.tool_calls if it exists.
        # Otherwise, return None.
        #
        # This prevents an AttributeError when processing
        # messages that do not contain tool_calls.
        #
        # If tool_calls contains one or more requests,
        # iterate through them.
        #
        # An illustrative tool call looks like:
        #
        # {
        #     "name": "assess_fraud_risk",
        #     "args": {
        #         "claim_id": "CLM-000001"
        #     },
        #     "id": "call_123",
        #     "type": "tool_call"
        # }
        #
        # The LLM generates the tool name and arguments.
        # The LangChain runtime executes the Python tool.

        if getattr(message, "tool_calls", None):

            for call in message.tool_calls:

                # Display the selected tool name.
                print(f"Tool selected: {call['name']}")

                # Display the arguments generated by the LLM.
                print(f"Arguments: {call['args']}")


        # -------------------------------------------------
        # 10. Identify completed tool executions
        # -------------------------------------------------

        # A message with type="tool" represents
        # a response from a tool execution.
        #
        # message.name identifies the associated tool.
        #
        # This confirms that a tool response was recorded.
        # It does not necessarily mean that the tool
        # executed successfully, because the response
        # may contain an error.

        elif message.type == "tool":

            print(f"Tool completed: {message.name}")


    # -----------------------------------------------------
    # 11. Extract the final LLM response
    # -----------------------------------------------------

    # result["messages"] contains the accumulated messages.
    #
    # [-1] selects the last message.
    #
    # Under normal agent completion, this is the final
    # AIMessage containing the investigation response.
    #
    # .content extracts the generated response content.
    #
    # We return this content rather than the entire
    # conversation history.
    #
    # Note: LangChain message content can also contain
    # structured content blocks, although we expect
    # a text response in this implementation.

    return result["messages"][-1].content


# ---------------------------------------------------------
# 12. Test the agent independently
# ---------------------------------------------------------

# This block executes when the Python file is run
# directly or as a module.
#
# It does not execute when the file is imported
# by another Python module.

if __name__ == "__main__":

    # Define a comprehensive investigation request.
    #
    # According to our system prompt, the LLM should
    # select all three analytical tools.
    #
    # However, this behavior is not programmatically
    # enforced in this implementation.

    question = (
        "Conduct a comprehensive fraud investigation "
        "for claim CLM-000001."
    )

    # Execute the agent and retrieve the final response.
    response = run_investigation(question)

    # Display the generated investigation report.
    print("\n--- INVESTIGATION REPORT ---")
    print(response)