import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "model.pkl")

print("Model loaded successfully!")

hours = float(input("Enter study hours: "))

student = pd.DataFrame({
    "Hours": [hours]
})

prediction = model.predict(student)[0]

print(f"Predicted marks: {prediction:.2f}")