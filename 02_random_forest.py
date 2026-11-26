"""Practical 2: Random Forest Classifier (Breast Cancer dataset)"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 5-fold cross validation
scores = cross_val_score(rf, X, y, cv=5)
print("CV scores:", scores, "Mean:", scores.mean())

# Top 10 feature importances
idx = np.argsort(rf.feature_importances_)[::-1][:10]
plt.figure(figsize=(8, 5))
plt.barh(np.array(data.feature_names)[idx][::-1], rf.feature_importances_[idx][::-1])
plt.xlabel("Importance")
plt.title("Top 10 Feature Importances - Random Forest")
plt.tight_layout()
plt.show()
