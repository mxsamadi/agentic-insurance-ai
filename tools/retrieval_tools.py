from pathlib import Path

# Cache reusable objects to avoid repeatedly
# initializing the database and embedding model.
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

# Convert a Python function into a LangChain tool.
from langchain_core.tools import tool

import chromadb


# ---------------------------------------------------------
# 1. Configure paths and environment
# ---------------------------------------------------------

# Identify the project's root directory.
ROOT = Path(__file__).resolve().parents[1]

# Load the OpenAI API key.
load_dotenv(ROOT / ".env")

# Location of the persistent vector database.
DB_PATH = ROOT / "chroma_db"

# Must match the collection name used in ingest.py.
COLLECTION_NAME = "insurance_guidelines"


# ---------------------------------------------------------
# 2. Load and cache the ChromaDB collection
# ---------------------------------------------------------

# lru_cache stores the returned collection in memory.
#
# The first call initializes the database client
# and retrieves the collection.
#
# Subsequent calls reuse the cached collection
# within the same Python process.
#
# maxsize=1 means that at most one result is cached.

@lru_cache(maxsize=1)
def load_collection():

    # Connect to the existing persistent database.
    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    # Retrieve the collection created during ingestion.
    #
    # Unlike get_or_create_collection(), get_collection()
    # expects the collection to already exist.
    #
    # If ingestion has not been performed, this may
    # raise an exception.

    return client.get_collection(
        name=COLLECTION_NAME
    )


# ---------------------------------------------------------
# 3. Load and cache the embedding model
# ---------------------------------------------------------

# Reuse the embedding model object instead of
# initializing a new object for every retrieval.
#
# Important:
# Caching the model object does not cache the
# embeddings generated for individual queries.

@lru_cache(maxsize=1)
def load_embedding_model():

    # Use the same embedding model that was used
    # during document ingestion.
    #
    # Document vectors and query vectors must belong
    # to the same embedding space.
    #
    # By default, this model produces vectors
    # with 1,536 dimensions.

    return OpenAIEmbeddings(
        model="text-embedding-3-small"
    )


# ---------------------------------------------------------
# 4. Define the retrieval tool
# ---------------------------------------------------------

# @tool converts this Python function into a
# LangChain-compatible tool.
#
# LangChain uses the function name, type hints,
# and docstring to construct its tool schema.
#
# In our multi-agent workflow, the Investigation Agent
# invokes this tool directly through Python.

@tool
def retrieve_guidelines(query: str, top_k: int = 3) -> dict:
    """Retrieve relevant insurance investigation guidelines.

    Args:
        query: Investigation question or risk indicators.
        top_k: Number of relevant sections to retrieve.
    """


    # -----------------------------------------------------
    # 5. Validate the input
    # -----------------------------------------------------

    # strip() removes leading and trailing whitespace.
    #
    # Reject empty queries before making an API call.

    if not query.strip():
        return {"error": "Query cannot be empty."}

    # Limit the number of retrieved documents.
    #
    # Our current knowledge base contains 10 sections.
    #
    # The default top_k=3 means we normally retrieve
    # the three nearest document chunks.

    if not 1 <= top_k <= 10:
        return {"error": "top_k must be between 1 and 10."}


    # -----------------------------------------------------
    # 6. Load reusable resources
    # -----------------------------------------------------

    try:

        # These functions reuse cached objects
        # after their first successful execution.

        collection = load_collection()
        embedding_model = load_embedding_model()

        # Ensure the knowledge base contains documents.
        #
        # Avoid an unnecessary embedding API call
        # if there is nothing to retrieve.

        if collection.count() == 0:
            return {"error": "Knowledge base is empty."}


        # -------------------------------------------------
        # 7. Generate the query embedding
        # -------------------------------------------------

        # Convert the natural language query into
        # a numerical vector.
        #
        # Unlike embed_documents(), which accepts
        # multiple documents, embed_query() accepts
        # one query string.
        #
        # This operation makes an OpenAI embedding
        # API request.
        #
        # Example input:
        # "Recently purchased insurance policy
        #  with multiple previous claims"
        #
        # Example output:
        # [0.012, -0.035, 0.028, ..., 0.017]
        #
        # The actual vector contains 1,536 dimensions.

        query_embedding = embedding_model.embed_query(query)


        # -------------------------------------------------
        # 8. Perform semantic search in ChromaDB
        # -------------------------------------------------

        # Search for stored document vectors that are
        # nearest to the query vector.
        #
        # ChromaDB uses the cosine distance metric
        # configured during document ingestion.
        #
        # query_embeddings expects a list of query
        # vectors because it supports batch queries.
        #
        # We have one query, so we wrap its vector
        # inside another list.

        results = collection.query(

            query_embeddings=[query_embedding],

            # Retrieve at most top_k documents.
            #
            # min() prevents requesting more documents
            # than currently exist in the collection.

            n_results=min(top_k, collection.count()),

            # Specify which information should be
            # returned for each matching document.
            #
            # documents: Original text content.
            # metadatas: Source information.
            # distances: Distance from the query vector.
            #
            # We do not request the document embeddings
            # because they are unnecessary for the LLM.

            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )


        # -------------------------------------------------
        # 9. Prepare structured retrieval results
        # -------------------------------------------------

        retrieved_guidelines = []

        # ChromaDB returns nested lists because it
        # supports multiple queries in a single request.
        #
        # Since we submitted only one query, [0]
        # selects the results for that query.
        #
        # zip() combines corresponding documents,
        # metadata dictionaries, and distances.
        #
        # Each iteration processes one retrieved chunk.

        for document, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):

            retrieved_guidelines.append({

                # Construct a human-readable citation
                # from stored document metadata.
                #
                # Example:
                # GUIDE-001, Section 2
                #
                # The citation is generated deterministically,
                # not invented by the LLM.

                "citation": (
                    f"{metadata['document_id']}, "
                    f"Section {metadata['section']}"
                ),

                # Original section heading.
                "title": metadata["title"],

                # Source document filename.
                "source": metadata["source"],

                # Document version for traceability.
                "version": metadata["version"],

                # Original guideline text.
                #
                # This is the information that the LLM
                # will use as supporting context.

                "content": document,

                # Convert cosine distance into
                # cosine similarity.
                #
                # Cosine distance = 1 - cosine similarity
                #
                # Therefore:
                # Cosine similarity = 1 - cosine distance
                #
                # Higher similarity indicates closer
                # vector alignment.
                #
                # Round to four decimal places for
                # readability.
                #
                # This is NOT a probability of relevance
                # or a calibrated confidence score.

                "similarity_score": round(
                    1 - float(distance), 4
                )
            })


        # -------------------------------------------------
        # 10. Return structured retrieval results
        # -------------------------------------------------

        # Return the original query, number of retrieved
        # documents, guideline content, and source metadata.
        #
        # The Investigation Agent will use these results
        # to construct the context for its LLM prompt.

        return {
            "query": query,
            "retrieved_count": len(retrieved_guidelines),
            "guidelines": retrieved_guidelines,

            # Clearly identify the knowledge base
            # as fictional demonstration material.

            "disclaimer": (
                "These are fictional investigation guidelines "
                "for a synthetic insurance demonstration."
            )
        }


    # -----------------------------------------------------
    # 11. Handle retrieval failures
    # -----------------------------------------------------

    # Possible failures include:
    #
    # - Missing ChromaDB collection
    # - Invalid OpenAI API key
    # - Network or API errors
    # - Embedding dimension mismatch
    # - Missing document metadata
    #
    # Return a structured error instead of allowing
    # the exception to propagate directly to the agent.

    except Exception as error:

        return {
            "error": (
                f"Knowledge base retrieval failed: "
                f"{type(error).__name__}"
            )
        }


# ---------------------------------------------------------
# 12. Test the retrieval tool independently
# ---------------------------------------------------------

if __name__ == "__main__":

    # Invoke the LangChain tool directly.
    #
    # No Supervisor Agent or generative LLM is needed
    # to perform this semantic search.

    result = retrieve_guidelines.invoke({
        "query": (
            "Recently purchased insurance policy "
            "with multiple previous claims"
        ),
        "top_k": 3
    })

    # Check whether retrieval failed.

    if "error" in result:
        print(result["error"])

    else:

        print("\n--- RETRIEVED GUIDELINES ---")

        # Display each retrieved document and its
        # associated source information.

        for guideline in result["guidelines"]:

            print("\nCitation:", guideline["citation"])
            print("Title:", guideline["title"])
            print("Similarity:", guideline["similarity_score"])
            print("Content:", guideline["content"])