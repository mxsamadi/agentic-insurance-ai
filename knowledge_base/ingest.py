from pathlib import Path
from dotenv import load_dotenv

# OpenAIEmbeddings converts text into numerical vectors
# that represent its semantic meaning.
from langchain_openai import OpenAIEmbeddings

# ChromaDB is our vector database.
import chromadb

# Regular expressions for document chunking
# and extracting section numbers.
import re


# ---------------------------------------------------------
# 1. Configure paths and environment
# ---------------------------------------------------------

# Identify the root directory of the project.
ROOT = Path(__file__).resolve().parents[1]

# Load the OpenAI API key from the .env file.
load_dotenv(ROOT / ".env")

# Path to our synthetic insurance guidelines.
DOCUMENT_PATH = (
    ROOT / "knowledge_base" / "investigation_guidelines.txt"
)

# Directory where ChromaDB stores its persistent data.
DB_PATH = ROOT / "chroma_db"

# A collection in ChromaDB is similar to a table
# in a traditional database, but designed to store
# and retrieve vector embeddings and associated data.
COLLECTION_NAME = "insurance_guidelines"


# ---------------------------------------------------------
# 2. Define the document ingestion function
# ---------------------------------------------------------

def ingest_documents():

    # Read the entire text document as a Python string.
    #
    # UTF-8 supports a wide range of characters.
    text = DOCUMENT_PATH.read_text(encoding="utf-8")


    # -----------------------------------------------------
    # 3. Structure-based document chunking
    # -----------------------------------------------------

    # Split the document whenever a new section begins.
    #
    # Regular expression:
    #
    # SECTION  = Literal text
    # \d+      = One or more digits
    # :        = Literal colon
    # (?=...)  = Positive lookahead
    #
    # Positive lookahead identifies the position of
    # a section heading without consuming the heading.
    #
    # Therefore, each resulting chunk retains its
    # original section number and title.
    #
    # Example:
    # SECTION 1: RISK ASSESSMENT
    # SECTION 2: RECENTLY PURCHASED POLICIES

    sections = re.split(
        r"(?=SECTION \d+:)",
        text
    )

    # Remove leading and trailing whitespace.
    #
    # Keep only sections that begin with "SECTION".
    #
    # This excludes the introductory document header
    # containing the document ID, version, and purpose.
    #
    # Our document contains 10 sections, so we expect
    # to create 10 chunks.

    chunks = [
        section.strip()
        for section in sections
        if section.strip().startswith("SECTION")
    ]

    print(f"Total chunks created: {len(chunks)}")


    # -----------------------------------------------------
    # 4. Initialize the embedding model
    # -----------------------------------------------------

    # OpenAI's text-embedding-3-small model converts
    # text into numerical vector representations.
    #
    # By default, each embedding contains 1,536
    # numerical dimensions.
    #
    # Texts with similar meanings tend to have
    # similar vector directions.
    #
    # This enables semantic search rather than
    # relying exclusively on keyword matching.
    #
    # Initializing the embedding model does not
    # itself generate embeddings.

    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )


    # -----------------------------------------------------
    # 5. Generate document embeddings
    # -----------------------------------------------------

    # Send the document chunks to the OpenAI
    # embedding service.
    #
    # Each chunk is converted into a numerical vector.
    #
    # With 10 chunks and 1,536 dimensions per chunk,
    # the resulting embeddings have a conceptual
    # shape of (10, 1536).
    #
    # embed_documents() accepts multiple documents
    # and can process them in batches.
    #
    # This operation consumes embedding API tokens.

    embeddings = embedding_model.embed_documents(chunks)

    # Display the number of dimensions in the
    # first embedding.

    print(
        f"Embedding dimensions: {len(embeddings[0])}"
    )


    # -----------------------------------------------------
    # 6. Initialize persistent ChromaDB storage
    # -----------------------------------------------------

    # PersistentClient stores the vector database
    # on disk instead of only keeping it in memory.
    #
    # This allows us to reuse the knowledge base
    # after restarting the Python application.
    #
    # We do not need to regenerate document embeddings
    # for every insurance investigation.

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )


    # -----------------------------------------------------
    # 7. Create or retrieve the vector collection
    # -----------------------------------------------------

    # If the collection does not exist, create it.
    #
    # If it already exists, retrieve it.
    #
    # hnsw:space specifies cosine distance as the
    # vector distance metric when creating the collection.
    #
    # HNSW stands for:
    # Hierarchical Navigable Small World.
    #
    # It is a graph-based indexing algorithm used
    # for efficient approximate nearest-neighbor search.
    #
    # Cosine distance compares vector directions
    # rather than their absolute magnitudes.

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )


    # -----------------------------------------------------
    # 8. Prepare document IDs and metadata
    # -----------------------------------------------------

    # Every stored chunk needs a unique identifier.
    #
    # Metadata provides additional information
    # about the source of each chunk.

    ids = []
    metadata = []

    for chunk in chunks:

        # Extract the section number using a
        # regular expression capture group.
        #
        # Example:
        #
        # SECTION 4: HIGH CLAIM-TO-VALUE RATIO
        #
        # Extracted value: "4"
        #
        # Parentheses define a capture group.
        # group(1) retrieves the captured digits.

        section_number = re.search(
            r"SECTION (\d+):",
            chunk
        ).group(1)

        # Create a unique and reproducible chunk ID.
        #
        # Examples:
        #
        # GUIDE-001-SECTION-1
        # GUIDE-001-SECTION-2
        # GUIDE-001-SECTION-3

        ids.append(f"GUIDE-001-SECTION-{section_number}")

        # Store descriptive information alongside
        # each document chunk and its embedding.
        #
        # Metadata supports source attribution,
        # citation generation, filtering, and traceability.

        metadata.append({

            # Identifier of the original document.
            "document_id": "GUIDE-001",

            # Original source filename.
            "source": "investigation_guidelines.txt",

            # Convert the section number from
            # a string to an integer.
            "section": int(section_number),

            # Extract the first line of the chunk,
            # which contains the section heading.
            "title": chunk.splitlines()[0],

            # Document version.
            "version": "1.0",

            # Explicitly identify the guidelines
            # as synthetic demonstration material.
            "synthetic": True
        })


    # -----------------------------------------------------
    # 9. Store documents in ChromaDB
    # -----------------------------------------------------

    # upsert combines UPDATE and INSERT.
    #
    # If a chunk ID does not exist, insert it.
    #
    # If a chunk ID already exists, update its
    # document, embedding, and metadata.
    #
    # This prevents duplicate records with the
    # same ID when the ingestion script is rerun.
    #
    # All four lists must correspond by position:
    #
    # ids[i]
    # chunks[i]
    # embeddings[i]
    # metadata[i]
    #
    # Together, these represent one stored record.

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadata
    )


    # -----------------------------------------------------
    # 10. Display ingestion results
    # -----------------------------------------------------

    # Count the total records currently stored
    # in the collection.

    print(f"Stored chunks: {collection.count()}")

    print("Knowledge base ingestion completed.")


# ---------------------------------------------------------
# 11. Execute ingestion when run directly
# ---------------------------------------------------------

# This prevents automatic document ingestion
# when the file is imported by another Python module.

if __name__ == "__main__":
    ingest_documents()