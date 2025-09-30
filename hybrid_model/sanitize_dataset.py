import pandas as pd

# Load the original preprocessed dataset
df = pd.read_csv('../data/preprocessed_crime_data.csv')
print("Original column names:", df.columns.tolist())

# Sanitize column names
df.columns = [col.replace('[', '_').replace(']', '_').replace('<', '_').replace('>', '_')
              .replace(',', '_').replace('(', '_').replace(')', '_') for col in df.columns]
print("Sanitized column names:", df.columns.tolist())

# Save the sanitized dataset
df.to_csv('../data/preprocessed_crime_data_sanitized.csv', index=False)
print("Sanitized dataset saved as 'preprocessed_crime_data_sanitized.csv'")