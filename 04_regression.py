"""Practical 4: Linear, Multiple and Polynomial Regression"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# ---------- 1. Simple Linear Regression (synthetic data) ----------
rng = np.random.RandomState(0)
X = 2 * rng.rand(100, 1)
y = 4 + 3 * X[:, 0] + rng.randn(100)

lin = LinearRegression().fit(X, y)
print("== Simple Linear Regression ==")
print(f"Intercept: {lin.intercept_:.3f}, Slope: {lin.coef_[0]:.3f}")
print("R2:", r2_score(y, lin.predict(X)))

plt.scatter(X, y, label="data")
plt.plot(X, lin.predict(X), color="red", label="fit")
plt.title("Simple Linear Regression"); plt.legend(); plt.show()

# ---------- 2. Multiple Linear Regression (Diabetes dataset) ----------
data = load_diabetes()
X_tr, X_te, y_tr, y_te = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42)
mlr = LinearRegression().fit(X_tr, y_tr)
pred = mlr.predict(X_te)
print("\n== Multiple Linear Regression ==")
print("Coefficients:", dict(zip(data.feature_names, np.round(mlr.coef_, 2))))
print("MSE:", mean_squared_error(y_te, pred))
print("R2 :", r2_score(y_te, pred))

# ---------- 3. Polynomial Regression (synthetic non-linear data) ----------
Xp = 6 * rng.rand(100, 1) - 3
yp = 0.5 * Xp[:, 0] ** 2 + Xp[:, 0] + 2 + rng.randn(100)

print("\n== Polynomial Regression ==")
xs = np.linspace(-3, 3, 200).reshape(-1, 1)
plt.scatter(Xp, yp, label="data", alpha=0.6)
for degree in (1, 2, 5):
    poly = PolynomialFeatures(degree=degree)
    model = LinearRegression().fit(poly.fit_transform(Xp), yp)
    r2 = r2_score(yp, model.predict(poly.transform(Xp)))
    print(f"Degree {degree}: R2 = {r2:.3f}")
    plt.plot(xs, model.predict(poly.transform(xs)), label=f"degree {degree}")
plt.title("Polynomial Regression"); plt.legend(); plt.show()
