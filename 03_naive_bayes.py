"""Practical 3: Naive Bayes Classifier (Gaussian NB on Iris)"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42, stratify=iris.target)

# ---- Using scikit-learn ----
nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred = nb.predict(X_test)
print("[sklearn] Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ---- From scratch ----
class GaussianNaiveBayes:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.mean = {c: X[y == c].mean(axis=0) for c in self.classes}
        self.var = {c: X[y == c].var(axis=0) + 1e-9 for c in self.classes}
        self.prior = {c: np.mean(y == c) for c in self.classes}

    def _log_posterior(self, x, c):
        log_lik = -0.5 * np.sum(np.log(2 * np.pi * self.var[c])
                                + (x - self.mean[c]) ** 2 / self.var[c])
        return np.log(self.prior[c]) + log_lik

    def predict(self, X):
        return np.array([max(self.classes, key=lambda c: self._log_posterior(x, c))
                         for x in X])

scratch = GaussianNaiveBayes()
scratch.fit(X_train, y_train)
print("[from scratch] Accuracy:", accuracy_score(y_test, scratch.predict(X_test)))
