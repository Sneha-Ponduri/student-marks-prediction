import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load dataset
data = pd.read_csv(BASE_DIR / "student_data.csv")

# Separate features and target
X = data[["Hours"]]
y = data["Marks"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
model_path = BASE_DIR / "model.pkl"

joblib.dump(model, model_path)

print("Model trained successfully!")
print("Model saved successfully!")
print("File location:", model_path)
print("File exists:", model_path.exists())