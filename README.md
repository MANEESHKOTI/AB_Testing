# A/B Testing Analysis Framework

## Overview
This project implements a reusable A/B testing framework in Python, designed to automate the statistical analysis of experiment data. It encapsulates the entire workflow from power analysis and data validation (SRM) to hypothesis testing (Chi-Square, T-Test) and final reporting.

This framework is containerized with Docker to ensure reproducibility and portability.

## Project Structure
```text
.
├── config/
│   └── experiment_config.json  # Configuration for metrics and statistical parameters
├── data/
│   └── ab_test_data.csv        # The processed input dataset (ready for analysis)
├── output/                     # Generated results
│   ├── plots/                  # Visualizations (conversion rates, distributions)
│   ├── sample_size.json        # Power analysis results
│   ├── srm_check.json          # SRM validation results
│   ├── chi_square_results.json # Primary metric analysis
│   ├── t_test_results.json     # Secondary metric analysis
│   └── summary_report.json     # Final recommendation
├── src/
│   └── analysis.py             # Main analysis pipeline script
├── fix_data.py                 # Utility script to transform raw data to the required schema
├── Dockerfile                  # Docker image definition
├── docker-compose.yml          # Container orchestration service
├── .env.example                # Template for environment variables
└── README.md                   # Project documentation
Setup & Configuration
Prerequisites: Ensure Docker and Docker Compose are installed.

Environment Variables: Create a .env file from the example.

Bash
cp .env.example .env
INPUT_DATA_PATH: Path to your CSV file (default: data/ab_test_data.csv)

CONFIG_PATH: Path to your config JSON (default: config/experiment_config.json)

OUTPUT_DIR: Destination for results (default: output/)

Data Preparation:
The framework expects a CSV with specific columns: user_id, group, converted, revenue.

Note: If you are using the raw "Mobile Games A/B Testing" dataset, run the included utility script first to standardize the columns:

Bash
python3 fix_data.py
Usage
Run the entire analysis pipeline with a single command:

Bash
docker-compose run --rm analysis
What this does:

Builds the Python environment (Pandas, Statsmodels, SciPy).

Mounts your local data/, config/, and output/ directories.

Executes the analysis pipeline.

Saves all reports and plots to output/.

Methodology
The analysis follows a strict frequentist approach:

Power Analysis: Calculates the required sample size based on alpha (0.05) and power (0.80) defined in experiment_config.json.

SRM Check: Validates the random assignment using a Chi-Square Goodness of Fit test. If Sample Ratio Mismatch (SRM) is detected, the experiment is flagged as compromised.

Primary Metric (Categorical): Uses a Chi-Square Test of Independence to detect significant differences in conversion rates.

Secondary Metric (Continuous): Uses a Two-Sample T-Test to analyze revenue per converted user.

Reporting: Generates a summary_report.json with a final recommendation ("Ship", "Iterate", or "Abandon") based on the combination of statistical significance and SRM checks.

Outputs
Plots:

conversion_rate_comparison.png: Bar chart with 95% Confidence Intervals.

revenue_distribution.png: Distribution of revenue for converted users.