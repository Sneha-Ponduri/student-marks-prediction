import numpy as np

X = np.array([1, 2, 3, 4, 5])
y = np.array([15, 25, 35, 45, 55])

# Initialize parameters
m = 0.0
c = 0.0

learning_rate = 0.01
epochs = 5000

n = len(X)

for i in range(epochs):

    # Calculate predictions
    y_pred = m * X + c

    # Calculate error
    error = y_pred - y

    # Calculate gradients
    dm = (2 / n) * np.sum(X * error)
    dc = (2 / n) * np.sum(error)

    # Update parameters
    m = m - learning_rate * dm
    c = c - learning_rate * dc

    # Calculate loss
    loss = np.mean((m * X + c - y) ** 2)

    if i % 500 == 0:
        print("Epoch:", i, "Loss:", loss)

print("Final slope:", m)
print("Final intercept:", c)

print("Prediction for 7 hours:", m * 7 + c)