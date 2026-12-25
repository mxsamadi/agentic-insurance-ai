# pathlib provides a platform-independent way
# to work with files and directories.
from pathlib import Path

# subprocess allows us to execute other Python
# modules as separate processes.
import subprocess

# sys provides access to the current Python interpreter.
import sys

# os provides access to environment variables.
import os

# Load environment variables from a .env file.
from dotenv import load_dotenv


# ---------------------------------------------------------
# 1. Identify the project root directory
# ---------------------------------------------------------

# __file__ represents the current Python file.
#
# resolve() returns its absolute path.
#
# parent returns the directory containing this file.
#
# Since initialize_platform.py is located directly
# in the project root, we only need .parent.

ROOT = Path(__file__).resolve().parent


# Load the OpenAI API key and other environment variables.
# Existing environment variables are not overwritten
# by default.

load_dotenv(ROOT / ".env")


# ---------------------------------------------------------
# 2. Define a reusable module execution function
# ---------------------------------------------------------

def run_module(module_name):

    # Display which module is currently being executed.
    print(f"Initializing: {module_name}")

    # Execute a Python module in a separate process.
    #
    # sys.executable:
    # Uses the same Python interpreter that is running
    # this initialization script.
    #
    # This helps ensure that the subprocess uses
    # the correct virtual environment.
    #
    # "-m":
    # Executes a Python module by its module name.
    #
    # cwd=ROOT:
    # Sets the working directory to the project root.
    #
    # check=True:
    # Raises an exception if the subprocess returns
    # a nonzero exit code.
    #
    # subprocess.run() waits for the module to finish
    # before continuing to the next instruction.

    subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=ROOT,
        check=True
    )


# ---------------------------------------------------------
# 3. Define the platform initialization function
# ---------------------------------------------------------

def initialize_platform():

    # Verify that the OpenAI API key is configured.
    #
    # The key is required for embedding generation
    # and LLM-powered investigations.
    #
    # This checks whether the key exists and is nonempty,
    # not whether it is valid or authorized.

    if not os.getenv("OPENAI_API_KEY"):

        raise RuntimeError(
            "OPENAI_API_KEY is not configured."
        )


    # -----------------------------------------------------
    # 4. Define the required artifact paths
    # -----------------------------------------------------

    # Synthetic insurance claims dataset.
    dataset = ROOT / "data" / "insurance_claims.csv"

    # Trained supervised XGBoost fraud risk model.
    risk_model = ROOT / "models" / "risk_model.joblib"

    # Trained unsupervised Isolation Forest anomaly model.
    anomaly_model = ROOT / "models" / "anomaly_model.joblib"

    # SQLite file used by the persistent ChromaDB database.
    #
    # Its existence is used as a basic indicator
    # that the vector database has been initialized.

    vector_db = ROOT / "chroma_db" / "chroma.sqlite3"


    # -----------------------------------------------------
    # 5. Generate the synthetic dataset if missing
    # -----------------------------------------------------

    # The dataset must be available before training
    # either machine learning model.
    #
    # exists() checks whether the specified path exists.

    if not dataset.exists():

        # Equivalent to running:
        # python -m data.generate_data

        run_module("data.generate_data")


    # -----------------------------------------------------
    # 6. Train the supervised risk model if missing
    # -----------------------------------------------------

    # If the saved XGBoost model does not exist,
    # execute the risk model training pipeline.
    #
    # The training module saves the trained pipeline
    # as risk_model.joblib.

    if not risk_model.exists():

        # Equivalent to running:
        # python -m models.train_risk_model

        run_module("models.train_risk_model")


    # -----------------------------------------------------
    # 7. Train the unsupervised anomaly model if missing
    # -----------------------------------------------------

    # If the saved Isolation Forest model does not exist,
    # execute the anomaly model training pipeline.
    #
    # The training module saves the trained pipeline
    # as anomaly_model.joblib.

    if not anomaly_model.exists():

        # Equivalent to running:
        # python -m models.train_anomaly_model

        run_module("models.train_anomaly_model")


    # -----------------------------------------------------
    # 8. Initialize the RAG knowledge base if missing
    # -----------------------------------------------------

    # If the ChromaDB SQLite file does not exist,
    # execute the knowledge base ingestion module.
    #
    # This module:
    # - Reads the investigation guidelines.
    # - Splits the document into sections.
    # - Generates embeddings using OpenAI.
    # - Stores documents and embeddings in ChromaDB.
    #
    # Embedding generation requires an OpenAI API call.

    if not vector_db.exists():

        # Equivalent to running:
        # python -m knowledge_base.ingest

        run_module("knowledge_base.ingest")


    # -----------------------------------------------------
    # 9. Report successful initialization
    # -----------------------------------------------------

    # This statement is reached if all required
    # initialization commands complete without exceptions.

    print("Platform initialization completed.")

    # Return a success indicator.
    # Streamlit caches this returned value.

    return True


# ---------------------------------------------------------
# 10. Execute initialization as a standalone script
# ---------------------------------------------------------

# This block runs only when the file is executed directly.
#
# It does not run automatically when the function
# is imported into streamlit_app.py.

if __name__ == "__main__":

    initialize_platform()