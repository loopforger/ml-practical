"""Practical 7: K-Means and K-Medoids clustering"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import pairwise_distances

X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=42)

# ---------- K-Means ----------
# Elbow method to choose k
inertias = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_
            for k in range(1, 9)]
kmeans = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)
print("K-Means silhouette score:", silhouette_score(X, kmeans.labels_))

# ---------- K-Medoids (PAM-style, from scratch) ----------
def k_medoids(X, k, max_iter=100, seed=42):
    rng = np.random.RandomState(seed)
    D = pairwise_distances(X)                      # distance matrix
    medoids = rng.choice(len(X), k, replace=False)
    for _ in range(max_iter):
        labels = np.argmin(D[:, medoids], axis=1)  # assign to nearest medoid
        new_medoids = medoids.copy()
        for i in range(k):
            members = np.where(labels == i)[0]
            # new medoid = member with minimum total distance to the others
            costs = D[np.ix_(members, members)].sum(axis=1)
            new_medoids[i] = members[np.argmin(costs)]
        if set(new_medoids) == set(medoids):
            break
        medoids = new_medoids
    labels = np.argmin(D[:, medoids], axis=1)
    return medoids, labels

medoids, med_labels = k_medoids(X, 4)
print("K-Medoids silhouette score:", silhouette_score(X, med_labels))

# ---------- Plots ----------
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
ax[0].plot(range(1, 9), inertias, marker="o")
ax[0].set(title="Elbow Method (K-Means)", xlabel="k", ylabel="Inertia")

ax[1].scatter(X[:, 0], X[:, 1], c=kmeans.labels_, cmap="viridis", s=20)
ax[1].scatter(*kmeans.cluster_centers_.T, c="red", marker="X", s=200, label="centroids")
ax[1].set_title("K-Means"); ax[1].legend()

ax[2].scatter(X[:, 0], X[:, 1], c=med_labels, cmap="viridis", s=20)
ax[2].scatter(*X[medoids].T, c="red", marker="X", s=200, label="medoids")
ax[2].set_title("K-Medoids"); ax[2].legend()
plt.tight_layout(); plt.show()
