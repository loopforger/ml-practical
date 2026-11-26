"""Practical 6: K-Nearest Neighbours (Iris dataset)"""
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42, stratify=iris.target)

# Feature scaling matters for distance-based methods
scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

# ---- Using scikit-learn ----
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_s, y_train)
y_pred = knn.predict(X_test_s)
print("[sklearn] Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---- From scratch ----
def knn_predict(X_train, y_train, x, k=5):
    dists = np.linalg.norm(X_train - x, axis=1)
    nearest = y_train[np.argsort(dists)[:k]]
    return Counter(nearest).most_common(1)[0][0]

scratch_pred = [knn_predict(X_train_s, y_train, x, 5) for x in X_test_s]
print("[from scratch] Accuracy:", accuracy_score(y_test, scratch_pred))

# ---- Choosing the best K ----
ks = range(1, 26)
accs = [accuracy_score(y_test,
        KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train).predict(X_test_s))
        for k in ks]
print("Best K:", ks[int(np.argmax(accs))])

plt.plot(ks, accs, marker="o")
plt.xlabel("K"); plt.ylabel("Test accuracy"); plt.title("KNN: accuracy vs K")
plt.show()
