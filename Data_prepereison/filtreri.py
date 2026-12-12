
import pandas as pd

df = pd.read_csv('output_file.csv')

columns_to_check = [
    'IC173Q02JA', 'PA175Q03JA', 'PA175Q04JA',
    'PV1MATH', 'PV2MATH', 'PV3MATH', 'PV4MATH', 
    'PV5MATH', 'PV6MATH', 'PV7MATH', 'PV8MATH', 
    'PV9MATH', 'PV10MATH'
]

subset_df = df[columns_to_check]

output_filename = 'extracted_math_and_survey_data.csv'
subset_df.to_csv(output_filename, index=False)

print(f"Data successfully saved to {output_filename}")

print("\n--- First 5 Rows ---")
print(subset_df.head())