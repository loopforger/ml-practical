"""Practical 10: Principal Component Analysis (Iris dataset)"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

iris = load_iris()
X = StandardScaler().fit_transform(iris.data)
y = iris.target

# ---- From scratch (eigen-decomposition of covariance matrix) ----
cov = np.cov(X.T)
eig_vals, eig_vecs = np.linalg.eigh(cov)
order = np.argsort(eig_vals)[::-1]
eig_vals, eig_vecs = eig_vals[order], eig_vecs[:, order]
print("Eigenvalues:", eig_vals)
print("Explained variance ratio (scratch):", eig_vals / eig_vals.sum())
X_scratch = X @ eig_vecs[:, :2]

# ---- Using scikit-learn ----
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
print("Explained variance ratio (sklearn):", pca.explained_variance_ratio_)
print("Total variance retained:", pca.explained_variance_ratio_.sum())

# ---- Plots ----
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for c, name in enumerate(iris.target_names):
    ax[0].scatter(X_pca[y == c, 0], X_pca[y == c, 1], label=name)
ax[0].set(title="Iris projected on 2 principal components", xlabel="PC1", ylabel="PC2")
ax[0].legend()

full = PCA().fit(X)
ax[1].plot(range(1, 5), np.cumsum(full.explained_variance_ratio_), marker="o")
ax[1].set(title="Cumulative explained variance", xlabel="Components", ylabel="Ratio")
plt.tight_layout(); plt.show()
