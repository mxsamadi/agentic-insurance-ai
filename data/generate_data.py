from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# 1. Reproducibility and dataset size
# ---------------------------------------------------------

# Initialize a random number generator with a fixed seed.
# This allows us to reproduce the same synthetic dataset
# when running the same code in a compatible environment.
rng = np.random.default_rng(42)

# Number of synthetic insurance claims to generate.
n = 20000

# ---------------------------------------------------------
# 2. Generate synthetic insurance claims
# ---------------------------------------------------------

# Each row represents an insurance claim.
# Statistical distributions are selected based on the nature
# of each variable.
# All distribution parameters are manually specified for
# demonstration purposes, not estimated from real claims.

df = pd.DataFrame({

    # Generate unique claim IDs with six-digit formatting.
    # Example: CLM-000001, CLM-000002, ..., CLM-020000.
    "claim_id": [f"CLM-{i:06d}" for i in range(1, n + 1)],

    # Discrete uniform distribution.
    # Generate policy IDs between 10000 and 24999.
    # Policy IDs can repeat because multiple claims may
    # belong to the same insurance policy.
    "policy_id": rng.integers(10000, 25000, n),

    # Discrete uniform distribution.
    # Generate policy ages between 1 and 3649 days.
    # Recently purchased policies are assigned higher
    # simulated fraud risk later in the code.
    "policy_age_days": rng.integers(1, 3650, n),

    # Continuous uniform distribution.
    # Annual premiums range from $600 to $3500.
    # Expected annual premium = (600 + 3500) / 2 = $2050.
    "annual_premium": rng.uniform(600, 3500, n).round(2),

    # Lognormal distribution for insurance claim severity.
    # Claim amounts are positive and right-skewed,
    # allowing for occasional large insurance losses.
    #
    # Mean of underlying normal distribution = 8.5.
    # Standard deviation of underlying normal = 0.9.
    #
    # Median claim amount = exp(8.5).
    # Expected claim amount = exp(8.5 + 0.9**2 / 2).
    "claim_amount": rng.lognormal(8.5, 0.9, n).round(2),

    # Continuous uniform distribution.
    # Vehicle values range from $5000 to $80000.
    # Used later to calculate the claim-to-value ratio.
    "vehicle_value": rng.uniform(5000, 80000, n).round(2),

    # Categorical distribution.
    # Randomly assign claim types according to predefined
    # probabilities, which must sum to 1.
    #
    # Collision: 65%
    # Theft:     15%
    # Fire:       5%
    # Other:     15%
    "claim_type": rng.choice(
        ["Collision", "Theft", "Fire", "Other"],
        size=n,
        p=[0.65, 0.15, 0.05, 0.15]
    ),

    # Poisson distribution for count data.
    # Lambda = 0.8, representing the expected number
    # of previous claims per observation.
    #
    # For a Poisson distribution:
    # Mean = Variance = Lambda.
    "previous_claims": rng.poisson(0.8, n),

    # Exponential distribution for waiting times.
    # Scale = 3, meaning an expected continuous reporting
    # delay of 3 days before integer conversion.
    #
    # astype(int) truncates decimal values to whole days.
    # Most claims are reported quickly, while some have
    # longer reporting delays.
    "days_to_report": rng.exponential(3, n).astype(int),

    # Bernoulli distribution (Binomial with one trial).
    # 1 = Police report available (75% probability).
    # 0 = No police report (25% probability).
    "police_report": rng.binomial(1, 0.75, n),

    # Poisson distribution for the number of witnesses.
    # Lambda = 0.7.
    # Probability of no witnesses = exp(-0.7) = 49.66%.
    "witness_count": rng.poisson(0.7, n)
})

# ---------------------------------------------------------
# 3. Generate repair estimates
# ---------------------------------------------------------

# Generate repair estimates as a random proportion of
# the claim amount.
#
# The multiplier follows a uniform distribution between
# 0.4 and 1.2.
#
# Unlike most initial features, repair_estimate is
# explicitly dependent on claim_amount.
#
# Example:
# Claim amount = $10000
# Random multiplier = 0.6
# Repair estimate = $6000
#
# This introduces discrepancies between the claim amount
# and the estimated repair cost.

df["repair_estimate"] = (
    df["claim_amount"] * rng.uniform(0.4, 1.2, n)
).round(2)

# ---------------------------------------------------------
# 4. Feature engineering
# ---------------------------------------------------------

# Calculate the claim amount relative to the vehicle value.
#
# This provides more context than the claim amount alone.
# For example, a $15000 claim on a $20000 vehicle is
# different from a $15000 claim on an $80000 vehicle.
#
# A ratio greater than 0.8 is treated as a risk indicator
# in our synthetic fraud generation process.
#
# A high ratio is not necessarily evidence of fraud.

df["claim_to_value_ratio"] = (
    df["claim_amount"] / df["vehicle_value"]
).round(4)

# ---------------------------------------------------------
# 5. Simulate fraud risk using a logistic function
# ---------------------------------------------------------

# Define a logistic data-generating process:
#
# log(p / (1 - p)) = intercept + sum(beta_i * x_i)
#
# Each condition returns True or False, which is treated
# as 1 or 0 when multiplied by its coefficient.
#
# This is a vectorized calculation across all claims.
#
# The coefficients are manually specified rather than
# estimated by fitting a logistic regression model.
#
# Each coefficient represents a change in log-odds.
# exp(coefficient) represents the corresponding odds ratio,
# holding all other risk indicators constant.

log_odds = (

    # Baseline log-odds when no risk indicators are present.
    # Corresponds to a baseline fraud probability of 2.19%.
    -3.8

    # Recently purchased policy.
    # Odds multiplier = exp(1.5) = 4.48.
    + 1.5 * (df["policy_age_days"] < 90)

    # Three or more previous claims.
    # Odds multiplier = exp(1.3) = 3.67.
    + 1.3 * (df["previous_claims"] >= 3)

    # Claim amount exceeds 80% of the vehicle value.
    # Odds multiplier = exp(1.4) = 4.06.
    + 1.4 * (df["claim_to_value_ratio"] > 0.8)

    # Missing police report.
    # Odds multiplier = exp(0.8) = 2.23.
    + 0.8 * (df["police_report"] == 0)

    # Reporting delay greater than 10 days.
    # Odds multiplier = exp(0.9) = 2.46.
    + 0.9 * (df["days_to_report"] > 10)

    # No witnesses available.
    # Odds multiplier = exp(0.5) = 1.65.
    + 0.5 * (df["witness_count"] == 0)

    # Claim amount is more than 80% higher than
    # the estimated repair cost.
    # Odds multiplier = exp(0.7) = 2.01.
    + 0.7 * (
        df["claim_amount"] > 1.8 * df["repair_estimate"]
    )
)

# ---------------------------------------------------------
# 6. Convert log-odds into probabilities
# ---------------------------------------------------------

# Apply the sigmoid (logistic) function:
#
# p = 1 / (1 + exp(-z))
#
# The sigmoid transforms any real-valued log-odds
# into a probability between 0 and 1.
#
# Negative log-odds produce probabilities below 50%.
# Zero log-odds produces a probability of 50%.
# Positive log-odds produce probabilities above 50%.
#
# Each claim now has its own simulated fraud probability.

fraud_probability = 1 / (1 + np.exp(-log_odds))

# ---------------------------------------------------------
# 7. Generate probabilistic fraud labels
# ---------------------------------------------------------

# Generate one Bernoulli outcome for each claim:
#
# Y_i ~ Bernoulli(p_i)
#
# 1 = Fraudulent claim
# 0 = Non-fraudulent claim
#
# Instead of applying a deterministic probability threshold,
# we randomly generate labels using claim-specific
# fraud probabilities.
#
# For example, a claim with a 70% fraud probability has
# a 70% chance of receiving label 1 and a 30% chance
# of receiving label 0.
#
# This introduces uncertainty into the classification problem.
#
# Neither fraud_probability nor log_odds is saved as a
# predictor, because they directly encode the target-
# generating mechanism.

df["is_fraud"] = rng.binomial(1, fraud_probability)

# ---------------------------------------------------------
# 8. Save the synthetic dataset
# ---------------------------------------------------------

# __file__ represents the path of the current Python script.
# Path(__file__).parent returns the containing directory.
#
# Save the CSV file inside the data directory regardless
# of the terminal's current working directory.

output_path = Path(__file__).parent / "insurance_claims.csv"

# index=False prevents Pandas from saving its row index
# as an additional CSV column.
df.to_csv(output_path, index=False)

# ---------------------------------------------------------
# 9. Display dataset summary
# ---------------------------------------------------------

print("Dataset generated successfully!")

# len(df) returns the total number of observations.
# :, adds thousands separators.
print(f"Total claims: {len(df):,}")

# Since is_fraud contains only zeros and ones,
# its sum equals the total number of fraudulent claims.
print(f"Fraudulent claims: {df['is_fraud'].sum():,}")

# The mean of a binary variable equals the proportion
# of observations belonging to class 1.
# :.2% formats the result as a percentage.
print(f"Fraud rate: {df['is_fraud'].mean():.2%}")

# Display the location of the generated CSV file.
print(f"Saved to: {output_path}")

# Display the first five records for inspection.
print("\nFirst five records:")
print(df.head())