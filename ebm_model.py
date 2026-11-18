import gc
import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from interpret.glassbox import ExplainableBoostingRegressor

start_time = time.time()

# Define dataset path and target variable
file_path = "new_output_file_2022.csv"
target_col = "PV1MATH"

# Selected school-related predictor variables
selected_features = [
    "ST226Q01JA", "ST261Q01JA", "ST261Q02JA", "ST261Q03JA", "ST261Q04JA", "ST261Q05JA",
    "ST261Q06JA", "ST261Q07JA", "ST261Q08JA", "ST261Q09JA", "ST261Q10JA", "ST261Q11JA",
    "ST322Q01JA", "ST322Q04JA", "ST059Q01TA", "ST059Q02JA", "ST296Q01JA", "ST296Q04JA",
    "ST272Q01JA", "ST273Q01JA", "ST273Q02JA", "ST273Q03JA", "ST273Q06JA", "ST273Q07JA",
    "ST270Q01JA", "ST270Q02JA", "ST270Q03JA", "ST270Q04JA", "ST285Q01JA", "ST285Q02JA",
    "ST285Q03JA", "ST285Q04JA", "ST285Q05JA", "ST285Q06JA", "ST285Q07JA", "ST285Q08JA",
    "ST285Q09JA", "ST283Q01JA", "ST283Q02JA", "ST283Q03JA", "ST283Q04JA", "ST283Q05JA",
    "ST283Q06JA", "ST283Q07JA", "ST283Q08JA", "ST283Q09JA", "ST275Q01WA", "ST275Q02WA",
    "ST275Q03WA", "ST275Q04WA", "ST275Q05WA", "ST275Q06WA", "ST275Q07WA", "ST275Q08WA",
    "ST275Q09WA", "ST276Q01JA", "ST276Q02JA", "ST276Q03JA", "ST276Q04JA", "ST276Q05JA",
    "ST276Q06JA", "ST276Q07JA", "ST276Q08JA", "ST276Q09JA", "ST276Q10JA", "ST289Q01WA",
    "ST289Q02JA", "ST289Q03WA", "ST289Q04JA", "ST289Q05WA", "ST289Q06JA", "ST289Q07JA",
    "ST289Q08WA", "ST289Q09WA", "ST289Q10WA", "ST289Q11WA", "ST289Q14JA", "ST293Q01JA",
    "ST293Q02JA", "ST293Q03JA", "ST293Q04JA", "ST293Q05JA", "ST293Q06JA", "ST293Q07JA",
    "ST293Q08JA", "ST293Q09JA", "ST292Q01JA", "ST292Q02JA", "ST292Q03JA", "ST292Q04JA",
    "ST292Q05JA", "ST292Q06JA", "ST297Q01JA", "ST297Q03JA", "ST297Q05JA", "ST297Q06JA",
    "ST297Q07JA", "ST297Q09JA", "ST335Q01JA", "ST335Q02JA", "ST335Q03JA", "ST335Q05JA",
    "ST335Q06JA", "ST335Q07JA", "ST337Q01JA", "ST337Q02JA", "ST337Q03JA", "ST337Q04JA",
    "ST337Q05JA", "ST337Q06JA", "ST337Q07JA", "ST337Q08JA", "ST330Q01WA", "ST330Q02WA",
    "ST330Q03WA", "ST330Q04WA", "ST330Q06WA", "ST330Q07WA", "ST330Q08WA", "ST330Q09WA",
    "ST330Q11WA", "ST330D10WA", "ST324Q10JA", "ST324Q11JA", "ST324Q12JA", "ST324Q13JA",
    "ST324Q14JA", "ST348Q01JA", "ST348Q02JA", "ST348Q03JA", "ST348Q04JA", "ST348Q05JA",
    "ST348Q06JA", "ST348Q07JA", "ST348Q08JA", "ST349Q01JA", "ST350Q01JA", "ST351Q01JA",
    "ST351Q02JA", "ST351Q03JA", "ST351Q04JA", "ST351Q05JA", "ST351Q06JA", "ST351Q07JA",
    "ST351Q08JA", "ST352Q01JA", "ST352Q02JA", "ST352Q03JA", "ST352Q04JA", "ST352Q07JA",
    "ST354Q02JA", "ST354Q03JA", "ST354Q04JA", "ST354Q05JA", "ST354Q06JA", "ST354Q07JA",
    "ST354Q08JA", "ST354Q09JA", "ST355Q01JA", "ST356Q01JA", "STUDYHMW", "STRESAGR",
    "EFFORT1", "EFFORT2", "AGE", "GRADE", "ISCEDP", "IMMIG", "COBN_S", "REPEAT",
    "MISSSC", "SKIPPING", "EXPECEDU", "MATHPREF", "MATHEASE", "MATHMOT", "DURECEC",
    "BSMJ", "SISCO", "RELATST", "BELONG", "BULLIED", "FEELSAFE", "SCHRISK", "PERSEVAGR",
    "CURIOAGR", "COOPAGR", "EMPATAGR", "ASSERAGR", "EMOCOAGR", "GROSAGR", "DISCLIM",
    "TEACHSUP", "COGACRCO", "COGACMCO", "EXPOFA", "EXPO21ST", "MATHEFF", "MATHEF21",
    "FAMCON", "ANXMAT", "MATHPERS", "CREATEFF", "CREATSCH", "CREATAS", "SCHSUST",
    "FCFMLRTY", "LIFESAT", "PSYCHSYM", "SOCCON", "EXPWB", "PQMCAR", "PQSCHOOL",
    "FL150Q01TA", "FL150Q02TA", "FL164Q01HA", "FL164Q02HA", "FL164Q03HA", "FL164Q04HA",
    "FL164Q06HA", "FL164Q07HA", "FL164Q08HA", "FL164Q11HA", "FL164Q12HA", "FL164Q13HA",
    "FL164Q16HA", "FL174Q01JA", "IC170Q01JA", "IC170Q02JA", "IC170Q03JA", "IC170Q04JA",
    "IC170Q05JA", "IC170Q06JA", "IC170Q07JA", "IC172Q01JA", "IC172Q02JA", "IC172Q03JA",
    "IC172Q04JA", "IC172Q05JA", "IC172Q06JA", "IC172Q07JA", "IC172Q08JA", "IC172Q09JA",
    "IC173Q02JA", "IC173Q04JA", "IC174Q01JA", "IC174Q02JA", "IC174Q03JA", "IC174Q04JA",
    "IC174Q05JA", "IC174Q06JA", "IC174Q07JA", "IC174Q08JA", "IC174Q09JA", "IC174Q10JA",
    "IC175Q01JA", "IC175Q02JA", "IC175Q03JA", "IC175Q05JA", "IC176Q01JA", "IC176Q02JA",
    "IC176Q03JA", "IC176Q04JA", "IC176Q05JA", "IC176Q06JA", "IC176Q07JA", "IC176Q08JA",
    "IC184Q01JA", "IC184Q02JA", "IC184Q03JA", "IC184Q04JA", "IC180Q04JA", "ICTSCH",
    "ICTAVSCH", "ICTQUAL", "ICTSUBJ", "ICTENQ", "ICTFEED", "ICTREG", "WB155Q03HA",
    "WB155Q09HA", "WB155Q10HA", "WB162Q08HA", "WB165Q01HA", "WB166Q01HA", "WB166Q02HA",
    "WB166Q03HA", "WB166Q04HA", "WB171Q01HA", "WB171Q02HA", "WB171Q03HA", "WB171Q04HA",
    "WB031Q01NA"
]

# Load dataset and filter valid columns
print("Loading dataset...")
available_cols = pd.read_csv(file_path, nrows=0).columns.tolist()
valid_features = [col for col in selected_features if col in available_cols]

df = pd.read_csv(file_path, usecols=[target_col] + valid_features)
df = df.dropna(subset=[target_col])

# Optimize memory usage by downcasting numeric columns to float32
for col in df.select_dtypes(include=['float64', 'int64']).columns:
    df[col] = df[col].astype('float32')

print(f"Dataset loaded successfully. Total rows: {len(df)}")

X = df[valid_features]
y = df[target_col]

# Split data into train (70%), validation (15%), and test (15%) sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=7, shuffle=True)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=7, shuffle=True)

# Release unused memory prior to model training
del df, X, y, X_temp, y_temp
gc.collect()

# Initialize and train the Explainable Boosting Regressor
print("Training EBM model...")
ebm = ExplainableBoostingRegressor(
    interactions=0,
    outer_bags=1,
    max_bins=64,
    random_state=7,
    n_jobs=2
)
ebm.fit(X_train, y_train)

# Evaluate model performance on validation and test sets
val_pred = ebm.predict(X_val)
test_pred = ebm.predict(X_test)

print("\n==========================================")
print(f"Validation -> RMSE: {root_mean_squared_error(y_val, val_pred):.2f} | MAE: {mean_absolute_error(y_val, val_pred):.2f}")
print(f"Test       -> RMSE: {root_mean_squared_error(y_test, test_pred):.2f} | MAE: {mean_absolute_error(y_test, test_pred):.2f}")
print("==========================================\n")

# Extract and display top 10 most important features
importances = pd.DataFrame({
    'Feature': ebm.term_names_,
    'Importance': ebm.term_importances()
}).sort_values(by='Importance', ascending=False)

print("Top 10 Most Important Features:")
print(importances.head(10).to_string(index=False))
print(f"\nTotal runtime: {(time.time() - start_time) / 60:.1f} minutes")
