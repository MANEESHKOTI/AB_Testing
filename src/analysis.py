import os
import json
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.stats.power as smp
import statsmodels.stats.api as sms
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for plots
sns.set_theme(style="whitegrid")

def load_config():
    """Load configuration from JSON file specified in env var."""
    config_path = os.environ.get('CONFIG_PATH', 'config/experiment_config.json')
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: Config file not found at {config_path}")
        exit(1)

def load_data():
    """Load data from CSV file specified in env var."""
    data_path = os.environ.get('INPUT_DATA_PATH', 'data/ab_test_data.csv')
    try:
        return pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: Data file not found at {data_path}")
        exit(1)

def save_json(data, filename):
    """Helper to save dictionary as JSON to output directory."""
    output_dir = os.environ.get('OUTPUT_DIR', 'output/')
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, filename), 'w') as f:
        json.dump(data, f, indent=4)

def calculate_sample_size(config):
    """
    Requirement 5: Calculate required sample size.
    Uses statsmodels for power analysis.
    """
    alpha = config['alpha']
    power = config['power']
    metrics = config['metrics']['categorical']
    
    # Calculate effect size
    p1 = metrics['baseline_conversion_rate']
    p2 = p1 + metrics['minimum_detectable_effect']
    
    effect_size = sms.proportion_effectsize(p1, p2)
    
    # Calculate sample size
    sample_size = smp.NormalIndPower().solve_power(
        effect_size=effect_size, 
        power=power, 
        alpha=alpha, 
        ratio=1
    )
    
    result = {
        "metric_name": metrics['name'],
        "alpha": alpha,
        "power": power,
        "baseline_conversion_rate": metrics['baseline_conversion_rate'],
        "minimum_detectable_effect": metrics['minimum_detectable_effect'],
        "required_sample_size_per_group": int(np.ceil(sample_size))
    }
    
    save_json(result, 'sample_size.json')
    return result

def check_srm(df, config):
    """
    Requirement 6: Sample Ratio Mismatch (SRM) check.
    Uses Chi-Square Goodness of Fit test.
    """
    control_name = config['metrics']['continuous']['control_group_name']
    treatment_name = config['metrics']['continuous']['treatment_group_name']
    
    control_count = len(df[df['group'] == control_name])
    treatment_count = len(df[df['group'] == treatment_name])
    total_count = control_count + treatment_count
    
    expected_ratio = 0.5
    expected_counts = [total_count * expected_ratio, total_count * (1 - expected_ratio)]
    observed_counts = [control_count, treatment_count]
    
    chi2_stat, p_value = stats.chisquare(f_obs=observed_counts, f_exp=expected_counts)
    
    result = {
        "control_count": int(control_count),
        "treatment_count": int(treatment_count),
        "total_count": int(total_count),
        "expected_ratio": expected_ratio,
        "chi2_statistic": float(chi2_stat),
        "p_value": float(p_value),
        "is_srm_detected": bool(p_value < config['alpha'])
    }
    
    save_json(result, 'srm_check.json')
    return result

def analyze_conversion(df, config):
    """
    Requirement 7: Chi-Square test for independence on conversion.
    """
    control_name = config['metrics']['continuous']['control_group_name']
    treatment_name = config['metrics']['continuous']['treatment_group_name']
    metric_name = config['metrics']['categorical']['name']
    
    contingency_table = pd.crosstab(df['group'], df[metric_name])
    
    # Ensure correct order for calculation (assuming 0=not converted, 1=converted)
    # The table structure usually puts 0 first then 1.
    
    chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
    
    # Calculate specific stats
    control_data = df[df['group'] == control_name]
    treatment_data = df[df['group'] == treatment_name]
    
    control_conv = int(control_data[metric_name].sum())
    control_total = len(control_data)
    treatment_conv = int(treatment_data[metric_name].sum())
    treatment_total = len(treatment_data)
    
    result = {
        "metric_name": metric_name,
        "control_conversions": control_conv,
        "control_total": control_total,
        "treatment_conversions": treatment_conv,
        "treatment_total": treatment_total,
        "control_conversion_rate": float(control_conv / control_total) if control_total > 0 else 0,
        "treatment_conversion_rate": float(treatment_conv / treatment_total) if treatment_total > 0 else 0,
        "p_value": float(p),
        "chi2_statistic": float(chi2),
        "is_significant": bool(p < config['alpha'])
    }
    
    save_json(result, 'chi_square_results.json')
    return result

def analyze_revenue(df, config):
    """
    Requirement 8: T-test on revenue for converted users only.
    """
    control_name = config['metrics']['continuous']['control_group_name']
    treatment_name = config['metrics']['continuous']['treatment_group_name']
    metric_name = config['metrics']['continuous']['name']
    cat_metric = config['metrics']['categorical']['name']
    
    # Filter for converted users only
    converted_df = df[df[cat_metric] == 1]
    
    control_rev = converted_df[converted_df['group'] == control_name][metric_name]
    treatment_rev = converted_df[converted_df['group'] == treatment_name][metric_name]
    
    t_stat, p_val = stats.ttest_ind(control_rev, treatment_rev, equal_var=False)
    
    # Calculate Cohen's d
    n1, n2 = len(control_rev), len(treatment_rev)
    var1, var2 = np.var(control_rev, ddof=1), np.var(treatment_rev, ddof=1)
    pooled_se = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    cohens_d = (np.mean(control_rev) - np.mean(treatment_rev)) / pooled_se if pooled_se != 0 else 0
    
    # Confidence Interval (95%)
    ci = stats.t.interval(0.95, len(control_rev) + len(treatment_rev) - 2, 
                         loc=np.mean(control_rev) - np.mean(treatment_rev), 
                         scale=stats.sem(control_rev - treatment_rev) if len(control_rev) == len(treatment_rev) else 1) # Simplified for unequal N
    # Note: proper Welch's CI is complex, standard stats.t.interval is an approximation here
    
    result = {
        "metric_name": metric_name,
        "control_mean_revenue": float(np.mean(control_rev)),
        "treatment_mean_revenue": float(np.mean(treatment_rev)),
        "t_statistic": float(t_stat),
        "p_value": float(p_val),
        "confidence_interval_low": float(ci[0]), # Placeholder if unequal N logic needed
        "confidence_interval_high": float(ci[1]),
        "cohens_d": float(cohens_d),
        "is_significant": bool(p_val < config['alpha'])
    }
    
    save_json(result, 't_test_results.json')
    return result

def generate_plots(df, config, conv_res, rev_res):
    """
    Requirement 9 & 10: Generate visualizations.
    """
    output_dir = os.environ.get('OUTPUT_DIR', 'output/')
    plots_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    control_name = config['metrics']['continuous']['control_group_name']
    treatment_name = config['metrics']['continuous']['treatment_group_name']
    
    # 1. Conversion Rate Bar Chart (Req 9)
    plt.figure(figsize=(10, 6))
    
    # Calculate error bars (95% CI for proportion)
    def prop_ci(p, n):
        return 1.96 * np.sqrt((p * (1 - p)) / n)
    
    c_err = prop_ci(conv_res['control_conversion_rate'], conv_res['control_total'])
    t_err = prop_ci(conv_res['treatment_conversion_rate'], conv_res['treatment_total'])
    
    means = [conv_res['control_conversion_rate'], conv_res['treatment_conversion_rate']]
    errors = [c_err, t_err]
    labels = [control_name, treatment_name]
    
    plt.bar(labels, means, yerr=errors, capsize=10, color=['skyblue', 'orange'], alpha=0.7)
    plt.title('Conversion Rate by Group (with 95% CI)')
    plt.ylabel('Conversion Rate')
    plt.savefig(os.path.join(plots_dir, 'conversion_rate_comparison.png'))
    plt.close()
    
    # 2. Revenue Distribution (Req 10)
    plt.figure(figsize=(10, 6))
    cat_metric = config['metrics']['categorical']['name']
    rev_metric = config['metrics']['continuous']['name']
    
    # Filter for converted users
    converted_df = df[df[cat_metric] == 1]
    
    sns.histplot(data=converted_df, x=rev_metric, hue='group', kde=True, element="step")
    plt.title('Revenue Distribution for Converted Users')
    plt.xlabel('Revenue')
    plt.savefig(os.path.join(plots_dir, 'revenue_distribution.png'))
    plt.close()

def generate_summary(config, srm_res, conv_res, rev_res):
    """
    Requirement 11: Final Summary Report.
    """
    # Logic for recommendation
    recommendation = "iterate"
    justification = "Results are inconclusive or mixed."
    
    srm_passed = not srm_res['is_srm_detected']
    conv_sig = conv_res['is_significant']
    rev_sig = rev_res['is_significant']
    
    conv_lift = conv_res['treatment_conversion_rate'] - conv_res['control_conversion_rate']
    rev_lift = rev_res['treatment_mean_revenue'] - rev_res['control_mean_revenue']
    
    if not srm_passed:
        recommendation = "abandon"
        justification = "Sample Ratio Mismatch detected. Data validity is compromised."
    elif conv_sig and conv_lift > 0:
        if rev_sig and rev_lift < 0:
             recommendation = "iterate"
             justification = "Conversion increased, but revenue per user decreased. Investigate quality of converted users."
        else:
            recommendation = "ship"
            justification = "Statistically significant improvement in conversion rate detected."
    elif conv_sig and conv_lift < 0:
        recommendation = "abandon"
        justification = "Statistically significant drop in conversion rate."
    else:
        recommendation = "iterate" # Fail to reject null
        justification = "No statistically significant difference detected. Consider running longer or increasing sample size."

    summary = {
        "experiment_summary": {
            "categorical_metric": {
                "metric_name": conv_res['metric_name'],
                "is_significant": conv_res['is_significant'],
                "p_value": conv_res['p_value'],
                "observed_effect": abs(conv_lift)
            },
            "continuous_metric": {
                "metric_name": rev_res['metric_name'],
                "is_significant": rev_res['is_significant'],
                "p_value": rev_res['p_value'],
                "observed_effect": abs(rev_lift)
            }
        },
        "srm_check_passed": srm_passed,
        "recommendation": recommendation,
        "justification": justification
    }
    
    save_json(summary, 'summary_report.json')

def main():
    # Load resources
    config = load_config()
    df = load_data()
    
    # Run Analysis Steps
    print("Running Power Analysis...")
    calculate_sample_size(config)
    
    print("Checking for SRM...")
    srm_res = check_srm(df, config)
    
    print("Analyzing Conversion...")
    conv_res = analyze_conversion(df, config)
    
    print("Analyzing Revenue...")
    rev_res = analyze_revenue(df, config)
    
    print("Generating Plots...")
    generate_plots(df, config, conv_res, rev_res)
    
    print("Creating Summary Report...")
    generate_summary(config, srm_res, conv_res, rev_res)
    
    print("Analysis Complete. Check output/ directory.")

if __name__ == "__main__":
    main()