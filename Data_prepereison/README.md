# Predicting mathematics performance on PISA data

Project in Machine Learning (MTAT.03.227)

## Data preparation files

- `loeandmed.py` reads the PISA `.sav` file (`CY09_MS_STU_PUF.sav`) and saves it as a CSV file (`output_file.csv`).
- `Puhastan_CSV.py` selects specified mathematics score and survey features from the source file (`output_file_2022.csv`) and saves them to `new_output_file_2022.csv`.
- `filtreri.py` extracts selected mathematics score and survey features from `output_file.csv` and saves them to `extracted_math_and_survey_data.csv`.
- `keskmised.py` calculates and displays the mean, standard deviation, minimum, maximum, and mode for selected mathematics score columns.
- `Vaartuste_arv_tulbas.py` counts the non-empty values in each column of `new_output_file_2022.csv` and saves the results to `tulpade_vaartuste_arv.csv`.

