# ==================================================
#              CREDITWISE AI
#       Smart Credit Score Predictor
# ==================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("=" * 50)
print("             CREDITWISE AI")
print("       Smart Credit Score Predictor")
print("=" * 50)

print("\n[INFO] Initializing Machine Learning System...")
print("[SUCCESS] All libraries loaded successfully!")
print("[STATUS] System is ready.")
# STEP 1: LOAD DATASET

data = pd.read_csv("credit_data.csv")

print("\n" + "=" * 50)
print("          CUSTOMER DATA ANALYSIS")
print("=" * 50)

print("\nTotal Customers:", len(data))
print("Total Features:", len(data.columns))

print("\nDataset Preview:")
print(data.head())

print("\nDataset Information:")
print(data.info())

print("\nMissing Values:")
print(data.isnull().sum())
# STEP 2: DATA PREPROCESSING

print("\n" + "=" * 50)
print("          DATA PREPROCESSING")
print("=" * 50)

# Check missing values
data = data.dropna()

# Separate input and output
X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

print("\n[SUCCESS] Missing values handled!")
print("[SUCCESS] Input features separated!")
print("[SUCCESS] Target variable separated!")

print("\nInput Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())

print("\nTotal Training Records:", len(X))
# STEP 3: SPLIT THE DATASET

print("\n" + "=" * 50)
print("          DATASET SPLITTING")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\n[SUCCESS] Dataset split completed!")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Total Records:", len(X))
# STEP 4: MODEL TRAINING

print("\n" + "=" * 50)
print("          MODEL TRAINING")
print("=" * 50)

# Create the ML model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

print("\n[SUCCESS] Model training completed!")
print("[INFO] Algorithm: Logistic Regression")
print("[STATUS] CREDITWISE AI is learning!")
# STEP 5: MODEL EVALUATION

print("\n" + "=" * 50)
print("          MODEL EVALUATION")
print("=" * 50)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n[SUCCESS] Model testing completed!")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# STEP 6: NEW CUSTOMER PREDICTION

print("\n" + "=" * 50)
print("       NEW CUSTOMER PREDICTION")
print("=" * 50)

new_customer = pd.DataFrame({
    "Income": [55000],
    "Age": [29],
    "Loan_Amount": [12000],
    "Credit_History": [1]
})

prediction = model.predict(new_customer)

print("\nCustomer Details:")
print(new_customer)

print("\nCREDITWISE AI RESULT:")

if prediction[0] == 1:
    print("Prediction: Eligible (Demo Result)")
else:
    print("Prediction: Not Eligible (Demo Result)")

print("\n[SUCCESS] Prediction completed!")
# STEP 7: DATA VISUALIZATION

print("\n" + "=" * 50)
print("          DATA VISUALIZATION")
print("=" * 50)

plt.figure(figsize=(8, 5))

sns.countplot(
    x="Loan_Status",
    data=data,
    hue="Loan_Status",
    palette="Set2",
    legend=False
)

plt.title("CREDITWISE AI - Loan Status Analysis")
plt.xlabel("Loan Status (0 = Not Approved, 1 = Approved)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("creditwise_analysis.png")

print("\n[SUCCESS] Graph saved successfully!")
print("[INFO] File: creditwise_analysis.png")

plt.show()