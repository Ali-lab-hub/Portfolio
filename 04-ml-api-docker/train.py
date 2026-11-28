"""Train a model and save it with its metrics. Run at build time so the container ships a ready model."""
import json

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)
model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, random_state=42)).fit(X_tr, y_tr)

metrics = {"accuracy": round(accuracy_score(y_te, model.predict(X_te)), 4),
           "roc_auc": round(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]), 4)}
joblib.dump({"model": model, "feature_names": list(data.feature_names),
             "classes": list(data.target_names), "example": X_te[0].tolist(), "metrics": metrics}, "model.joblib")
print(metrics)
