"""Practical 9: DBSCAN (density-based clustering)"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

X, _ = make_moons(n_samples=300, noise=0.07, random_state=42)
X = StandardScaler().fit_transform(X)

# k-distance graph helps choose eps
min_samples = 5
dists, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
k_dist = np.sort(dists[:, -1])

db = DBSCAN(eps=0.3, min_samples=min_samples).fit(X)
labels = db.labels_
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
print("Clusters found:", n_clusters)
print("Noise points  :", int((labels == -1).sum()))

km_labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].plot(k_dist); ax[0].set(title="k-distance graph", xlabel="Points (sorted)", ylabel="Distance")
ax[1].scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=20)
ax[1].set_title("DBSCAN (purple/-1 = noise)")
ax[2].scatter(X[:, 0], X[:, 1], c=km_labels, cmap="viridis", s=20)
ax[2].set_title("K-Means (fails on non-convex shapes)")
plt.tight_layout(); plt.show()
