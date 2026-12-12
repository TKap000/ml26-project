
import pandas as pd

input_file = 'new_output_file_2022.csv'
df = pd.read_csv(input_file)

value_counts = df.count().reset_index()

value_counts.columns = ['Tulba_nimi', 'Vaartuste_arv']

output_file = 'tulpade_vaartuste_arv.csv'
value_counts.to_csv(output_file, index=False)

print(f'Uus CSV-fail väärtuste arvuga on edukalt loodud: {output_file}')