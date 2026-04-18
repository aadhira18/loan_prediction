import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("loan_approval_dataset.csv")
df.columns = df.columns.str.strip()

# Clean strings
for col in df.select_dtypes(include=['object', 'string']).columns:
    df[col] = df[col].str.strip()

# Drop ID
if 'loan_id' in df.columns:
    df.drop('loan_id', axis=1, inplace=True)

# Fill missing
df.fillna(df.mean(numeric_only=True), inplace=True)

# Target
df['loan_status'] = df['loan_status'].map({'Approved':1, 'Rejected':0})

# Features
X = df.drop('loan_status', axis=1)
y = df['loan_status']

# Encode
X = pd.get_dummies(X, drop_first=True)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model + columns
with open("model.pkl", "wb") as f:
    pickle.dump((model, X.columns), f)

print("Model saved successfully!")