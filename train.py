# Loan Approval Prediction Model Training

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# 1. Load dataset
data = pd.read_csv("dataset/loan_approval_dataset.csv")

print("Dataset Loaded Successfully")
print("Columns:", data.columns)

# 2. Drop Loan_ID column if it exists
if "Loan_ID" in data.columns:
    data = data.drop("Loan_ID", axis=1)

# 3. Replace "3+" dependents with 3
if "Dependents" in data.columns:
    data["Dependents"] = data["Dependents"].replace("3+", 3)

# 4. Fill missing values (Forward Fill)
data = data.ffill()

# 5. Encode categorical columns
categorical_cols = [
    "Gender",
    "Married",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status"
]

le = LabelEncoder()

for col in categorical_cols:
    if col in data.columns:
        data[col] = le.fit_transform(data[col])

# 6. Split features and target
X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 9. Check Model Accuracy
print("\n" + "="*50)
print("MODEL PERFORMANCE METRICS")
print("="*50)

# Make predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate accuracy
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\n📊 ACCURACY SCORES:")
print(f"   Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"   Testing Accuracy:  {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Additional metrics
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)

print(f"\n📈 ADDITIONAL METRICS (Test Set):")
print(f"   Precision: {precision:.4f}")
print(f"   Recall:    {recall:.4f}")
print(f"   F1-Score:  {f1:.4f}")

# Confusion Matrix
print(f"\n🔲 CONFUSION MATRIX (Test Set):")
cm = confusion_matrix(y_test, y_test_pred)
print(cm)

# Classification Report
print(f"\n📋 CLASSIFICATION REPORT (Test Set):")
print(classification_report(y_test, y_test_pred))

print("="*50)

# 10. Save the trained model
pickle.dump(model, open("loan_model.pkl", "wb"))

print("✅ Model trained successfully")
print("Model saved as loan_model.pkl")