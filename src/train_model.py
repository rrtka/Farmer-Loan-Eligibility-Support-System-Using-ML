import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("../data/farmer_loan_dataset.csv")

# Drop risk_label if present
if "risk_label" in df.columns:
    df = df.drop(columns=["risk_label"])

# Encode categorical columns
cat_cols = [
    "education",
    "region",
    "crop_type",
    "irrigation",
    "past_loan_status",
    "loan_purpose"
]

le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Feature Engineering
df["income_per_acre"] = df["annual_income_inr"] / (df["land_size_acres"] + 1)
df["requested_to_income_ratio"] = df["loan_requested_inr"] / (df["annual_income_inr"] + 1)

# ✅ USE SAME NAME AS MODEL EXPECTS
df["risk_score_continuous"] = (
    (850 - df["credit_score"]) / 550 +
    df["requested_to_income_ratio"] +
    (df["past_loan_status"] / df["past_loan_status"].max())
)

# Features and target
X = df.drop("eligible", axis=1)
y = df["eligible"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
rf_model.fit(X_train, y_train)

# Evaluation
preds = rf_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))

# Save model and encoders
joblib.dump(rf_model, "../model/loan_model.pkl")
joblib.dump(le_dict, "../model/label_encoders.pkl")

print("✅ Model and encoders saved successfully")
