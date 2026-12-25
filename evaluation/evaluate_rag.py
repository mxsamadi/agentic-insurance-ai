# Measure retrieval execution time.
import time

# Organize evaluation results and calculate summary statistics.
import pandas as pd

# Import our semantic search tool.
from tools.retrieval_tools import retrieve_guidelines


# ---------------------------------------------------------
# 1. Define the evaluation dataset
# ---------------------------------------------------------

# Each test case contains:
#
# query:
# A natural language search query.
#
# relevant_sections:
# The manually identified relevant guideline sections.
# These represent our ground truth.
#
# We have 12 test cases:
# - 10 queries targeting individual sections.
# - 2 queries targeting multiple sections.
#
# The retrieval system does not receive the relevant
# section numbers when performing semantic search.

test_cases = [
    {
        "query": "Recently purchased insurance policy",
        "relevant_sections": [2]
    },
    {
        "query": "Multiple previous insurance claims",
        "relevant_sections": [3]
    },
    {
        "query": "Claim amount exceeds vehicle value",
        "relevant_sections": [4]
    },
    {
        "query": "Delayed reporting of an accident",
        "relevant_sections": [5]
    },
    {
        "query": "Missing police report and witnesses",
        "relevant_sections": [6]
    },
    {
        "query": "Discrepancy between claim and repair estimate",
        "relevant_sections": [7]
    },
    {
        "query": "Statistically unusual insurance claims",
        "relevant_sections": [8]
    },
    {
        "query": "Human review and automatic claim denial",
        "relevant_sections": [9]
    },
    {
        "query": "Uncalibrated predictive fraud risk scores",
        "relevant_sections": [1]
    },
    {
        "query": "AI hallucination and fabricated evidence",
        "relevant_sections": [10]
    },
    {
        "query": "New policy with multiple previous claims",
        "relevant_sections": [2, 3]
    },
    {
        "query": "Delayed reporting and missing police report",
        "relevant_sections": [5, 6]
    }
]


# ---------------------------------------------------------
# 2. Define the evaluation function
# ---------------------------------------------------------

# top_k controls how many guideline sections
# the retrieval system should return.
#
# The default value is 3.

def evaluate_rag(top_k=3):

    # Store evaluation results for individual queries.
    records = []


    # -----------------------------------------------------
    # 3. Evaluate each test query
    # -----------------------------------------------------

    for test in test_cases:

        # Extract the natural language query.
        query = test["query"]

        # Convert the ground truth into a set
        # for efficient comparison with retrieved sections.
        relevant = set(test["relevant_sections"])


        # -------------------------------------------------
        # 4. Measure retrieval latency
        # -------------------------------------------------

        # perf_counter() provides a high-resolution timer
        # suitable for measuring execution time.

        start = time.perf_counter()

        # Execute the retrieval tool.
        #
        # Internally, this operation:
        # 1. Generates the query embedding.
        # 2. Searches ChromaDB.
        # 3. Retrieves the top-k guideline sections.
        # 4. Constructs structured retrieval results.
        #
        # The expected relevant sections are not passed
        # to the retrieval tool.

        result = retrieve_guidelines.invoke({
            "query": query,
            "top_k": top_k
        })

        # Calculate elapsed time in seconds.
        #
        # This measures the entire retrieval tool call,
        # not just the ChromaDB search operation.

        latency = time.perf_counter() - start


        # -------------------------------------------------
        # 5. Check for retrieval errors
        # -------------------------------------------------

        # If retrieval fails, display the error.
        #
        # The evaluation continues so that failed
        # queries are included in the final results.

        if "error" in result:
            print(f"Retrieval failed: {result['error']}")


        # -------------------------------------------------
        # 6. Extract retrieved section numbers
        # -------------------------------------------------

        # Example citation:
        # "GUIDE-001, Section 2"
        #
        # split("Section ")[1] extracts "2".
        #
        # int() converts the string into an integer.
        #
        # Example retrieved list:
        # [2, 9, 3]
        #
        # The order is preserved because ranking
        # matters when calculating reciprocal rank.
        #
        # If retrieval fails, get() returns an empty list.

        retrieved = [
            int(item["citation"].split("Section ")[1])
            for item in result.get("guidelines", [])
        ]


        # -------------------------------------------------
        # 7. Count relevant retrieved sections
        # -------------------------------------------------

        # Set intersection identifies sections that
        # appear in both the retrieved results
        # and the ground truth.
        #
        # Example:
        #
        # Retrieved = [2, 9, 3]
        # Relevant  = {2, 3}
        #
        # Intersection = {2, 3}
        # Hits = 2
        #
        # Using sets prevents duplicate sections
        # from being counted multiple times.

        hits = len(set(retrieved) & relevant)


        # -------------------------------------------------
        # 8. Calculate Precision@K
        # -------------------------------------------------

        # Precision@K measures the proportion of
        # the requested top-k positions containing
        # relevant documents.
        #
        # Precision@K = Relevant retrieved / K
        #
        # Example:
        # 2 relevant sections among the top 3 results.
        #
        # Precision@3 = 2 / 3 = 66.67%

        precision = hits / top_k


        # -------------------------------------------------
        # 9. Calculate Recall@K
        # -------------------------------------------------

        # Recall@K measures the proportion of all
        # known relevant documents that were retrieved.
        #
        # Recall@K = Relevant retrieved / Total relevant
        #
        # Example:
        # Both expected relevant sections were retrieved.
        #
        # Recall@3 = 2 / 2 = 100%

        recall = hits / len(relevant)


        # -------------------------------------------------
        # 10. Calculate Reciprocal Rank
        # -------------------------------------------------

        # Reciprocal Rank measures the position of
        # the first relevant retrieved document.
        #
        # RR = 1 / Rank of first relevant document
        #
        # First relevant document at rank 1: RR = 1.00
        # First relevant document at rank 2: RR = 0.50
        # First relevant document at rank 3: RR = 0.33
        #
        # If no relevant document is retrieved,
        # Reciprocal Rank remains zero.

        reciprocal_rank = 0.0

        # enumerate(start=1) assigns ranking positions
        # beginning at 1 instead of Python's default 0.

        for rank, section in enumerate(retrieved, start=1):

            if section in relevant:

                reciprocal_rank = 1 / rank

                # Stop after finding the first
                # relevant document.

                break


        # -------------------------------------------------
        # 11. Store individual evaluation results
        # -------------------------------------------------

        records.append({

            # Original search query.
            "query": query,

            # Ground truth section numbers.
            "expected_sections": sorted(relevant),

            # Retrieved sections in ranked order.
            "retrieved_sections": retrieved,

            # Retrieval quality metrics.
            "precision": precision,
            "recall": recall,
            "reciprocal_rank": reciprocal_rank,

            # Binary hit indicator.
            #
            # At least one relevant document: 1
            # No relevant documents: 0

            "hit": int(hits > 0),

            # Total retrieval execution time.
            "latency_seconds": latency,

            # Store any retrieval error.
            "error": result.get("error", "")
        })


        # -------------------------------------------------
        # 12. Display individual query results
        # -------------------------------------------------

        print(f"\nQuery: {query}")
        print("Expected:", sorted(relevant))
        print("Retrieved:", retrieved)

        # .2% formats a decimal as a percentage
        # with two decimal places.

        print(f"Precision@{top_k}: {precision:.2%}")
        print(f"Recall@{top_k}: {recall:.2%}")

        print(f"Reciprocal Rank: {reciprocal_rank:.4f}")


    # -----------------------------------------------------
    # 13. Convert results into a DataFrame
    # -----------------------------------------------------

    # Each row represents one evaluation query.
    #
    # Each column represents a metric or other
    # information associated with that query.

    df = pd.DataFrame(records)


    # -----------------------------------------------------
    # 14. Calculate aggregate evaluation metrics
    # -----------------------------------------------------

    print("\n--- RAG EVALUATION SUMMARY ---")

    print(f"Total queries: {len(df)}")

    # Macro-average precision:
    # Calculate precision separately for each query,
    # then average across all queries.

    print(f"Precision@{top_k}: {df['precision'].mean():.2%}")

    # Macro-average recall:
    # Calculate recall separately for each query,
    # then average across all queries.

    print(f"Recall@{top_k}: {df['recall'].mean():.2%}")

    # Mean Reciprocal Rank (MRR):
    # Average reciprocal rank across all queries.
    #
    # A higher MRR indicates that the first relevant
    # document generally appears higher in the ranking.

    print(f"MRR@{top_k}: {df['reciprocal_rank'].mean():.4f}")

    # Hit Rate:
    # Percentage of queries for which at least
    # one relevant document was retrieved.
    #
    # Since hit contains only zeros and ones,
    # its mean equals the overall hit rate.

    print(f"Hit Rate@{top_k}: {df['hit'].mean():.2%}")


    # -----------------------------------------------------
    # 15. Calculate latency statistics
    # -----------------------------------------------------

    # Average retrieval execution time.

    print(
        f"Average latency: "
        f"{df['latency_seconds'].mean():.4f} seconds"
    )

    # P95 latency is the estimated 95th percentile
    # of observed retrieval execution times.
    #
    # It helps characterize slower retrieval requests
    # that may not be represented by average latency.

    print(
        f"P95 latency: "
        f"{df['latency_seconds'].quantile(0.95):.4f} seconds"
    )

    # Count queries that returned an error.
    #
    # The comparison creates Boolean values,
    # which sum() counts as ones and zeros.

    print(f"Retrieval errors: {(df['error'] != '').sum()}")


    # -----------------------------------------------------
    # 16. Save evaluation results
    # -----------------------------------------------------

    # Save individual query results for later analysis.
    #
    # Including top_k in the filename allows us
    # to compare different retrieval configurations.
    #
    # Examples:
    # rag_results_k1.csv
    # rag_results_k3.csv
    # rag_results_k5.csv
    #
    # index=False prevents Pandas from saving
    # the DataFrame row index as an additional column.

    df.to_csv(
        f"evaluation/rag_results_k{top_k}.csv",
        index=False
    )


# ---------------------------------------------------------
# 17. Execute the evaluation
# ---------------------------------------------------------

if __name__ == "__main__":

    # Evaluate the retrieval system using
    # the top three guideline sections.

    evaluate_rag(top_k=3)