"""Practical 8: Hierarchical Clustering - Single, Average and Complete link"""
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

X, _ = make_blobs(n_samples=40, centers=3, cluster_std=1.0, random_state=42)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for i, method in enumerate(["single", "average", "complete"]):
    Z = linkage(X, method=method)                      # build the hierarchy
    labels = fcluster(Z, t=3, criterion="maxclust")    # cut into 3 clusters

    dendrogram(Z, ax=axes[0, i])
    axes[0, i].set_title(f"{method.capitalize()} link - Dendrogram")

    axes[1, i].scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
    axes[1, i].set_title(f"{method.capitalize()} link - 3 clusters")
    print(f"{method:9s} cluster sizes:", [int((labels == c).sum()) for c in (1, 2, 3)])

plt.tight_layout()
plt.show()
