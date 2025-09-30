import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import VotingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

# Load sanitized data
df = pd.read_csv('../data/preprocessed_crime_data_sanitized.csv')
print("Dataset loaded:", df.shape)

# Recreate le_target for class labels
crime_types = [
    'Anti-social behaviour', 'Bicycle theft', 'Burglary', 'Criminal damage and arson',
    'Drugs', 'Other crime', 'Other theft', 'Possession of weapons', 'Public order',
    'Robbery', 'Shoplifting', 'Theft from the person', 'Vehicle crime',
    'Violence and sexual offences'
]
le_target = LabelEncoder()
le_target.fit(crime_types)
print("LabelEncoder initialized.")

# Define features and target
X = df.drop('Crime_type_encoded', axis=1)
y = df['Crime_type_encoded']
print("Unique Crime_type_encoded values:", sorted(y.unique()))

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Data split: Train", X_train.shape, "Test", X_test.shape)

# SMOTE
print("Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Sample 50,000 rows
print("Sampling 50,000 rows...")
X_train_res = X_train_res.sample(n=50000, random_state=42)
y_train_res = y_train_res.loc[X_train_res.index]
print("Train class distribution:", pd.Series(y_train_res).value_counts(normalize=True))

# Scale numerical
numerical_cols = ['Longitude', 'Latitude', 'Distance_from_center_km']
scaler = StandardScaler()
X_train_res[numerical_cols] = scaler.fit_transform(X_train_res[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
print("Numerical features scaled.")

# Feature selection
print("Selecting top 20 features...")
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train_res, y_train_res)
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]
selected_features = X_train_res.columns[indices][:20]
X_train_res = X_train_res[selected_features]
X_test = X_test[selected_features]
print("Selected features:", selected_features.tolist())
print("Train shape:", X_train_res.shape, "Test shape:", X_test.shape)

# Define models
xgb = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, objective='multi:softprob')
gnb = GaussianNB(var_smoothing=1e-9)

# Hybrid model
print("Training hybrid model...")
hybrid_model = VotingClassifier(
    estimators=[('xgb', xgb), ('gnb', gnb)],
    voting='soft'
)
hybrid_model.fit(X_train_res, y_train_res)

# Evaluate
y_pred = hybrid_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=crime_types)
print("\nHybrid Model Results:")
print(f"Accuracy: {accuracy:.4f}")
print("Classification Report:\n", report)

# Save model and scaler
joblib.dump(hybrid_model, 'hybrid_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(selected_features, 'selected_features.pkl')
print("Model, scaler, and features saved.")