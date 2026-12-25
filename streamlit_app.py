# Streamlit creates interactive web applications in Python.
import streamlit as st

# Pandas is used for data manipulation.
# This import is currently unused in this file.
import pandas as pd

# Plotly creates interactive visualizations.
import plotly.graph_objects as go

# Access and configure environment variables.
import os

# Import our automated platform initialization function.
from initialize_platform import initialize_platform


# ---------------------------------------------------------
# 1. Configure the Streamlit page
# ---------------------------------------------------------

# Set the browser tab title, icon, and page layout.
# Wide layout provides more horizontal dashboard space.

st.set_page_config(
    page_title="Agentic AI Insurance Platform",
    page_icon="🛡️",
    layout="wide"
)


# ---------------------------------------------------------
# 2. Configure OpenAI credentials
# ---------------------------------------------------------

# st.secrets provides access to securely configured
# application secrets, particularly during cloud deployment.
#
# If an OpenAI API key is available in Streamlit secrets,
# copy it into the process environment variables.
#
# The OpenAI and LangChain clients can then access it
# without hardcoding the API key in the source code.

if "OPENAI_API_KEY" in st.secrets:

    os.environ["OPENAI_API_KEY"] = str(
        st.secrets["OPENAI_API_KEY"]
    )


# ---------------------------------------------------------
# 3. Automatically initialize the platform
# ---------------------------------------------------------

# Streamlit normally reruns the Python script when
# users interact with widgets.
#
# @st.cache_resource caches the successful result
# of this function across reruns and user sessions
# within the running application process.
#
# This avoids repeatedly initializing the platform
# whenever the user changes a widget.
#
# show_spinner=False disables the default cache spinner
# because we provide our own loading message.

@st.cache_resource(show_spinner=False)
def prepare_platform():

    # Check whether the required dataset, trained models,
    # and vector database exist.
    #
    # Generate or build missing components as needed.

    return initialize_platform()


try:

    # Display a loading message during initialization.

    with st.spinner("Initializing AI platform..."):

        prepare_platform()

except Exception:

    # Display a generic error instead of exposing
    # internal exception details to the user.

    st.error(
        "Platform initialization failed. "
        "Please check the application configuration."
    )

    # Stop the current Streamlit script execution.
    st.stop()


# Import backend components after initialization.
#
# This ensures that the API credentials and required
# platform artifacts have been prepared first.

from api import investigate, InvestigationRequest
from tools.data_utils import load_claims


# ---------------------------------------------------------
# 4. Create the application header
# ---------------------------------------------------------

st.title("🛡️ Agentic AI Insurance Platform")

# Markdown allows formatted text and headings.
st.markdown(
    "### Intelligent Risk Assessment & Fraud Investigation"
)

# Display the technologies used in the project.
st.caption(
    "LangGraph | XGBoost | Isolation Forest | "
    "OpenAI | RAG | ChromaDB"
)

# Communicate important limitations to users.
st.info(
    "Portfolio demonstration using synthetic insurance data. "
    "Risk scores and anomalies are not proof of fraud."
)


# ---------------------------------------------------------
# 5. Create the sidebar
# ---------------------------------------------------------

# Components inside this block appear in the sidebar.

with st.sidebar:

    st.header("Investigation Settings")

    # Load the synthetic insurance claims dataset.
    # load_claims() uses caching in data_utils.py.
    claims = load_claims()


    # Create a dropdown containing available claim IDs.
    #
    # tolist() converts the Pandas Series into
    # a standard Python list.
    #
    # The selected claim ID is returned by selectbox().

    claim_id = st.selectbox(
        "Select Claim",
        claims["claim_id"].tolist()
    )


    # Allow users to select the type of investigation.

    investigation_type = st.selectbox(
        "Investigation Type",
        [
            "Comprehensive Investigation",
            "Fraud Risk Assessment",
            "Anomaly Detection",
            "Claim Risk Indicators"
        ]
    )


    # -----------------------------------------------------
    # 6. Construct investigation requests
    # -----------------------------------------------------

    # Map each investigation type to a natural language
    # question containing the selected claim ID.
    #
    # These questions are passed to the Supervisor Agent,
    # which determines the required specialist agents.

    questions = {
        "Comprehensive Investigation":
            f"Conduct a comprehensive fraud investigation for {claim_id}.",

        "Fraud Risk Assessment":
            f"Assess the fraud risk score of {claim_id}.",

        "Anomaly Detection":
            f"Detect anomalies for claim {claim_id}.",

        "Claim Risk Indicators":
            f"Identify risk indicators for {claim_id}."
    }


    # Create an editable text area containing the
    # default investigation question.
    #
    # Users can modify the question before submission.
    #
    # max_chars limits the input to 2000 characters,
    # consistent with our Pydantic request schema.

    question = st.text_area(
        "Investigation Request",
        value=questions[investigation_type],
        max_chars=2000
    )


    # Create the button that triggers investigation.
    #
    # st.button() returns True during the rerun
    # triggered by clicking the button.
    #
    # type="primary" emphasizes the main user action.
    # width="stretch" fills the available container width.

    run_button = st.button(
        "Run Investigation",
        type="primary",
        width="stretch"
    )

    st.divider()

    # Display the major architectural components.
    st.subheader("Platform Components")

    st.markdown("""
    - Supervisor Agent
    - Risk Agent
    - Anomaly Agent
    - Investigation Agent
    - Validation Agent
    - RAG Knowledge Base
    - AI Guardrails
    """)


# ---------------------------------------------------------
# 7. Display portfolio-level metrics
# ---------------------------------------------------------

st.subheader("Portfolio Overview")

# Divide the main page into four columns.
col1, col2, col3, col4 = st.columns(4)


# Display the total number of synthetic claims.
# :, adds thousands separators.

col1.metric(
    "Synthetic Claims",
    f"{len(claims):,}"
)


# Calculate the total claim amount across the dataset.
# :,.0f adds thousands separators and rounds
# the displayed amount to zero decimal places.

col2.metric(
    "Total Claim Amount",
    f"${claims['claim_amount'].sum():,.0f}"
)


# Display the number of AI agents and ML models.
# These are hardcoded architectural descriptions,
# not dynamically calculated counts.

col3.metric("AI Agents", "5")

col4.metric("ML Models", "2")


# ---------------------------------------------------------
# 8. Execute the investigation
# ---------------------------------------------------------

# Only execute the investigation when the user
# clicks the Run Investigation button.

if run_button:

    # Remove any previous investigation result.
    #
    # This prevents an old result from remaining visible
    # if the new investigation fails.
    #
    # None prevents a KeyError if "result" does not exist.

    st.session_state.pop("result", None)


    # Display a loading message while the backend runs.

    with st.spinner(
        "AI agents are analyzing the claim. Please wait..."
    ):

        try:

            # Create a validated Pydantic request object.
            #
            # This applies the question length constraints
            # defined in api.py.

            request = InvestigationRequest(
                question=question
            )


            # Directly call the investigation handler
            # imported from api.py.
            #
            # This is a normal Python function call.
            # It does not send an HTTP request and
            # does not require a running Uvicorn server.
            #
            # The function executes our LangGraph workflow
            # and returns an InvestigationResponse object.

            response = investigate(request)


            # Convert the Pydantic response into a dictionary.
            #
            # Store it in Streamlit session state so that
            # the result survives subsequent script reruns
            # within the current user session.

            st.session_state["result"] = (
                response.model_dump()
            )

        except Exception:

            # Display a generic investigation error.

            st.error(
                "Investigation failed. Verify the claim ID "
                "and application configuration."
            )


# ---------------------------------------------------------
# 9. Display investigation results
# ---------------------------------------------------------

# Only display results if an investigation response
# has been stored in the current session.

if "result" in st.session_state:

    # Retrieve the previously stored response.
    result = st.session_state["result"]

    st.divider()

    # Display the actual claim ID returned by the backend.
    st.header(
        f"Investigation Results: {result['claim_id']}"
    )


    # -----------------------------------------------------
    # 10. Display validation status
    # -----------------------------------------------------

    # Use different Streamlit message components
    # depending on the validation outcome.

    if result["validation_passed"]:

        st.success("Validation passed")

    else:

        st.error(
            "Validation failed. Investigation withheld."
        )


    # Display the human review flag.
    #
    # A human review flag does not mean that
    # a human has already reviewed the investigation.

    if result["human_review_required"]:

        st.warning("Human review required")

    else:

        st.info("Human review flag not triggered")


    # -----------------------------------------------------
    # 11. Display investigation metrics
    # -----------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    # Retrieve model scores from the API response.
    #
    # These values may be None if:
    # - The corresponding agent was not executed.
    # - The investigation failed validation.

    risk_score = result.get("risk_score")
    anomaly_score = result.get("anomaly_score")


    # Display the risk score with four decimal places.
    #
    # Use "N/A" when the score is unavailable.
    #
    # Checking "is not None" rather than simply
    # "if risk_score" ensures that zero is displayed
    # correctly as a valid score.

    col1.metric(
        "Fraud Risk Score",
        f"{risk_score:.4f}"
        if risk_score is not None
        else "N/A"
    )


    # Display the risk category.
    col2.metric(
        "Risk Level",
        result.get("risk_level") or "N/A"
    )


    # Display the Isolation Forest anomaly score.
    col3.metric(
        "Anomaly Score",
        f"{anomaly_score:.4f}"
        if anomaly_score is not None
        else "N/A"
    )


    # Display backend workflow execution time.
    col4.metric(
        "Execution Time",
        f"{result['latency_seconds']:.2f}s"
    )


    # -----------------------------------------------------
    # 12. Create the fraud risk gauge
    # -----------------------------------------------------

    # Only display the gauge when a risk score is available.

    if risk_score is not None:

        # Create a Plotly indicator visualization.
        #
        # gauge+number displays both the graphical
        # gauge and the numerical score.

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",

                # Position of the gauge indicator.
                value=risk_score,

                # Display four decimal places.
                number={"valueformat": ".4f"},

                title={
                    "text": "Uncalibrated Fraud Risk Score"
                },

                gauge={

                    # XGBoost output score range.
                    "axis": {"range": [0, 1]},

                    # Color of the indicator bar.
                    "bar": {"color": "#2563EB"},

                    # Display the manually defined
                    # risk classification thresholds.
                    #
                    # Green: Low risk
                    # Yellow: Medium risk
                    # Red: High risk

                    "steps": [
                        {
                            "range": [0, 0.4],
                            "color": "#BBF7D0"
                        },
                        {
                            "range": [0.4, 0.7],
                            "color": "#FDE68A"
                        },
                        {
                            "range": [0.7, 1],
                            "color": "#FECACA"
                        }
                    ]
                }
            )
        )

        # Set the visualization height in pixels.
        fig.update_layout(height=300)

        # Render the Plotly figure inside Streamlit.
        st.plotly_chart(
            fig,
            width="stretch"
        )

        # Remind users that the model score should not
        # be interpreted as a calibrated fraud probability.

        st.caption(
            "This score is not a calibrated probability "
            "of fraudulent activity."
        )


    # -----------------------------------------------------
    # 13. Create investigation result tabs
    # -----------------------------------------------------

    # Organize the investigation results into
    # four separate interface sections.

    tab1, tab2, tab3, tab4 = st.tabs([
        "Investigation Report",
        "Agent Execution",
        "Knowledge Sources",
        "System Details"
    ])


    # -----------------------------------------------------
    # 14. Tab 1: Investigation report
    # -----------------------------------------------------

    with tab1:

        st.subheader("AI Investigation Report")

        # Render the final report using Markdown.
        #
        # The API handler determines whether this contains
        # validated findings or a generic withheld message.

        st.markdown(result["final_report"])


        # Allow users to download the report as a text file.
        #
        # The filename contains the investigated claim ID.
        #
        # MIME type identifies the file as plain text.

        st.download_button(
            "Download Investigation Report",
            data=result["final_report"],
            file_name=(
                f"{result['claim_id']}_report.txt"
            ),
            mime="text/plain"
        )


    # -----------------------------------------------------
    # 15. Tab 2: Agent execution trace
    # -----------------------------------------------------

    with tab2:

        st.subheader("Multi-Agent Execution Trace")

        # Display the execution log in chronological order.
        #
        # enumerate(start=1) creates numbered entries.

        for index, entry in enumerate(
            result["execution_log"],
            start=1
        ):

            st.write(f"{index}. {entry}")


        # Display the agents selected by the supervisor.

        st.subheader("Selected Agents")

        for agent in result["selected_agents"]:

            # Convert internal agent names into
            # more readable display names.
            #
            # Example:
            # risk_agent -> Risk Agent

            st.write(
                agent.replace("_", " ").title()
            )


        # Display the agents that completed their tasks.

        st.subheader("Completed Agents")

        for agent in result["completed_agents"]:

            st.write(
                "Completed: "
                + agent.replace("_", " ").title()
            )


    # -----------------------------------------------------
    # 16. Tab 3: Retrieved knowledge sources
    # -----------------------------------------------------

    with tab3:

        st.subheader("Retrieved Knowledge Base Sources")

        # Check whether RAG retrieved guideline sources
        # that the API permits us to display.

        if result["sources"]:

            for source in result["sources"]:

                # Create an expandable section
                # for each retrieved guideline.

                with st.expander(source["title"]):

                    # Display the source citation.
                    st.write(
                        "Citation:",
                        source["citation"]
                    )

                    # Display the semantic similarity
                    # between the retrieval query
                    # and the guideline section.

                    st.write(
                        "Cosine similarity:",
                        source["similarity_score"]
                    )

        else:

            # Sources may be unavailable because RAG
            # was not required or validation failed.

            st.info(
                "No knowledge base sources available "
                "for this investigation."
            )


    # -----------------------------------------------------
    # 17. Tab 4: Structured system response
    # -----------------------------------------------------

    with tab4:

        st.subheader("Structured System Response")

        # Display the complete API response dictionary
        # in an interactive JSON format.
        #
        # This is the filtered InvestigationResponse,
        # not the complete internal LangGraph state.

        st.json(result)


# ---------------------------------------------------------
# 18. Display instructions before an investigation
# ---------------------------------------------------------

else:

    # If no investigation result exists in session state,
    # display instructions for using the application.

    st.markdown("""
    ### How to get started

    1. Select an insurance claim from the sidebar.
    2. Choose an investigation type.
    3. Click **Run Investigation**.
    4. Review the AI-generated results and supporting evidence.
    """)


# ---------------------------------------------------------
# 19. Create the application footer
# ---------------------------------------------------------

st.divider()

st.caption(
    "Agentic AI Insurance Risk & Fraud Detection Platform | "
    "Synthetic Data | Human-Centered Decision Support"
)