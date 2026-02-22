import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
from flask import Flask, request, jsonify

data = pd.read_csv('diabetes.csv')

# View first few rows
print("Sample Data:")
print(data.head())

# Check for missing or zero values
print("\nMissing values:")
print(data.isnull().sum())

print("\nZero-value counts:")
print((data == 0).sum())

# Replace zero values with NaN for specific columns (uncleaned values)
cols_with_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
data[cols_with_zero] = data[cols_with_zero].replace(0, pd.NA)

# Fill missing (NaN) values with column mean
data = data.fillna(data.mean())

# Split features and target
X = data.drop('Outcome', axis=1)
y = data['Outcome']

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Define hyperparameters for Grid Search
params = {'n_estimators': [50, 100, 150], 'max_depth': [4, 6, 8]}

# GridSearchCV for best parameters
grid = GridSearchCV(RandomForestClassifier(random_state=42), params, cv=5)
grid.fit(X_train, y_train)

# Get best model
best_model = grid.best_estimator_

# Predictions
y_pred = best_model.predict(X_test)

# Evaluation
print("Best Parameters:", grid.best_params_)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# Save the model
with open('diabetes_model1.pkl', 'wb') as f:
    pickle.dump(best_model, f)

# Save the scaler
with open('scaler1.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Model and scaler saved successfully!")

