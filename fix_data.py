import pandas as pd
import os

# Define paths
input_path = 'data/ab_test_data.csv'

# Check if file exists
if not os.path.exists(input_path):
    print(f"Error: Could not find {input_path}")
    exit(1)

# Load the current dataset
df = pd.read_csv(input_path)

print("Original columns:", df.columns.tolist())

# Rename columns to match PDF requirements
# We use 'retention_7' as the conversion metric
# We use 'sum_gamerounds' as the revenue/engagement metric
df_renamed = df.rename(columns={
    'userid': 'user_id',
    'version': 'group',
    'retention_7': 'converted',
    'sum_gamerounds': 'revenue'
})

# Standardize group names to 'control' and 'treatment'
# Mapping gate_30 -> control, gate_40 -> treatment
df_renamed['group'] = df_renamed['group'].replace({
    'gate_30': 'control', 
    'gate_40': 'treatment'
})

# Ensure 'converted' is an integer (0 or 1) instead of boolean
if df_renamed['converted'].dtype == 'bool':
    df_renamed['converted'] = df_renamed['converted'].astype(int)

# Select only the columns required by the PDF
final_df = df_renamed[['user_id', 'group', 'converted', 'revenue']]

# Overwrite the original file with the corrected format
final_df.to_csv(input_path, index=False)

print("\nSuccess! data/ab_test_data.csv has been updated.")
print("New columns:", final_df.columns.tolist())
print("You can now run the analysis.")