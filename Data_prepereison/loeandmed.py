
import pandas as pd
import pyreadstat


sav_file_path = "CY09_MS_STU_PUF.sav"
csv_file_path = "output_file.csv"


df, metadata = pyreadstat.read_sav(sav_file_path)


df.to_csv(csv_file_path, index=False)

print(f"Successfully converted {sav_file_path} to {csv_file_path}!")