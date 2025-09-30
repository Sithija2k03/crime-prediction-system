import pandas as pd

# Load dataset
df = pd.read_csv('../data/preprocessed_crime_data.csv')
print("Original column names:", df.columns.tolist())

# Check for problematic characters
problematic_cols = [col for col in df.columns if any(char in col for char in ['[', ']', '<'])]
if problematic_cols:
    print("Columns with problematic characters:", problematic_cols)
else:
    print("No columns with [ ], or < found.")