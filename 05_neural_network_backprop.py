"""Practical 5: Neural Network with Backpropagation (from scratch, NumPy)
Task: learn the XOR function, which a single-layer perceptron cannot solve."""
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):      # a = sigmoid(z)
    return a * (1 - a)

# XOR dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# Architecture: 2 -> 4 -> 1
n_in, n_hidden, n_out = 2, 4, 1
W1 = np.random.randn(n_in, n_hidden)
b1 = np.zeros((1, n_hidden))
W2 = np.random.randn(n_hidden, n_out)
b2 = np.zeros((1, n_out))

lr, epochs = 0.5, 10000
losses = []

for epoch in range(epochs):
    # ---- Forward pass ----
    a1 = sigmoid(X @ W1 + b1)
    a2 = sigmoid(a1 @ W2 + b2)

    loss = np.mean((y - a2) ** 2)
    losses.append(loss)

    # ---- Backward pass (backpropagation) ----
    d_out = (a2 - y) * sigmoid_derivative(a2)          # output layer error
    d_hidden = (d_out @ W2.T) * sigmoid_derivative(a1)  # propagate to hidden layer

    # ---- Gradient descent update ----
    W2 -= lr * a1.T @ d_out
    b2 -= lr * d_out.sum(axis=0, keepdims=True)
    W1 -= lr * X.T @ d_hidden
    b1 -= lr * d_hidden.sum(axis=0, keepdims=True)

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d}  Loss: {loss:.6f}")

print("\nFinal predictions:")
for xi, pi in zip(X, a2):
    print(f"{xi} -> {pi[0]:.4f} (rounded: {int(round(pi[0]))})")

plt.plot(losses)
plt.xlabel("Epoch"); plt.ylabel("MSE Loss"); plt.title("Backpropagation Training Loss")
plt.show()
