
import pandas as pd

df = pd.read_csv('extracted_math_and_survey_data.csv')

columns = [
    'PV1MATH', 'PV2MATH', 'PV3MATH', 'PV4MATH',
    'PV5MATH', 'PV6MATH', 'PV7MATH', 'PV8MATH',
    'PV9MATH', 'PV10MATH'
]

stats = pd.DataFrame({
    'Mean': df[columns].mean(),
    'Standard Deviation': df[columns].std(),
    'Min': df[columns].min(),
    'Max': df[columns].max(),
    'Mode': df[columns].mode().iloc[0]  # .iloc[0] takes the first mode if there are multiple
})

print(stats)