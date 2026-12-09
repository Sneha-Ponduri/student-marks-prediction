import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    KFold
)

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load dataset
data = pd.read_csv("student_data.csv")

# 2. Data preprocessing
data = data.dropna()
data = data.drop_duplicates()

data = data[
    (data["Hours"] >= 0) &
    (data["Hours"] <= 24) &
    (data["Marks"] >= 0) &
    (data["Marks"] <= 100)
]

data = data.reset_index(drop=True)

# 3. Separate features and target
X = data[["Hours"]]
y = data["Marks"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Create and train model
model = LinearRegression()

model.fit(X_train, y_train)

print("Model trained successfully!")

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

# 6. Generate predictions
y_pred = model.predict(X_test)

# 7. Compare actual and predicted values
results = pd.DataFrame({
    "Hours": X_test["Hours"].to_numpy(),
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred
})

results["Error"] = (
    results["Actual"] - results["Predicted"]
)

print("\nPrediction Results:")
print(results)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# 9. Compare training and testing performance
train_pred = model.predict(X_train)

train_mae = mean_absolute_error(
    y_train,
    train_pred
)

print("\nTraining MAE:", train_mae)
print("Testing MAE:", mae)

# 10. Cross-validation on training data
kf = KFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    LinearRegression(),
    X_train,
    y_train,
    cv=kf,
    scoring="neg_mean_absolute_error"
)

print("\nCross-validation MAE:", -cv_scores)
print("Average CV MAE:", -cv_scores.mean())

# 11. Visualize regression line
plt.scatter(
    X_train["Hours"],
    y_train,
    color="blue",
    label="Training Data"
)

plt.scatter(
    X_test["Hours"],
    y_test,
    color="orange",
    label="Testing Data"
)

X_sorted = X.sort_values("Hours")

plt.plot(
    X_sorted["Hours"],
    model.predict(X_sorted),
    color="red",
    label="Regression Line"
)

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Marks Prediction")
plt.legend()
plt.show()

# 12. User input
while True:

    user_input = input(
        "\nEnter study hours or 'exit': "
    )

    if user_input.strip().lower() == "exit":
        break

    try:
        hours = float(user_input)

        if not 1 <= hours <= 10:
            print("Enter hours between 1 and 10.")
            continue

        student = pd.DataFrame({
            "Hours": [hours]
        })

        prediction = model.predict(student)[0]

        prediction = max(0, min(100, prediction))

        print(f"Predicted Marks: {prediction:.2f}")

    except ValueError:
        print("Please enter a valid number.")