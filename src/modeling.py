"""Pelatihan multi-model terkontrol: setiap algoritma dibungkus dalam Pipeline
(preprocessor + model) sehingga imputasi/encoding/scaling hanya di-fit pada
data latih, termasuk di dalam setiap fold cross-validation."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest",
               "Gradient Boosting", "K-Nearest Neighbors"]

DEFAULT_PARAMS = {
    "Logistic Regression": {"C": 1.0},
    "Decision Tree": {"max_depth": 8},
    "Random Forest": {"n_estimators": 200, "max_depth": 0},
    "Gradient Boosting": {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 0},
    "K-Nearest Neighbors": {"n_neighbors": 15},
}


def _depth(v):
    return None if not v else int(v)


def make_estimator(name: str, params: dict, seed: int):
    p = {**DEFAULT_PARAMS[name], **(params or {})}
    if name == "Logistic Regression":
        return LogisticRegression(C=float(p["C"]), max_iter=2000)
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=_depth(p["max_depth"]), random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=int(p["n_estimators"]),
                                      max_depth=_depth(p["max_depth"]),
                                      n_jobs=-1, random_state=seed)
    if name == "Gradient Boosting":
        # implementasi gradient boosting berbasis histogram (scikit-learn),
        # jauh lebih cepat dari GradientBoostingClassifier pada ±30 ribu baris
        return HistGradientBoostingClassifier(max_iter=int(p["n_estimators"]),
                                              learning_rate=float(p["learning_rate"]),
                                              max_depth=_depth(p["max_depth"]),
                                              random_state=seed)
    if name == "K-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=int(p["n_neighbors"]), n_jobs=-1)
    raise ValueError(f"Algoritma tidak dikenal: {name}")


def cv_scoring(mode: str) -> dict[str, str]:
    if mode == "binary":
        return {"Accuracy": "accuracy", "Balanced Accuracy": "balanced_accuracy",
                "F1": "f1", "ROC-AUC": "roc_auc"}
    return {"Accuracy": "accuracy", "Balanced Accuracy": "balanced_accuracy",
            "F1": "f1_macro", "ROC-AUC": "roc_auc_ovr"}


def train_model(name: str, params: dict, preprocessor, X_train: pd.DataFrame, y_train,
                X_test: pd.DataFrame, y_test, *, mode: str, cv_folds: int, seed: int,
                importance_sample: int = 2000) -> dict:
    """Latih satu model: K-Fold CV pada data latih, fit penuh, prediksi data uji,
    dan permutation importance (pada level fitur asli) di subset data uji."""
    t0 = time.perf_counter()
    pipe = Pipeline([("prep", clone(preprocessor)), ("model", make_estimator(name, params, seed))])

    y_train = np.asarray(y_train)
    min_class = int(pd.Series(y_train).value_counts().min())
    folds = max(2, min(cv_folds, min_class))
    cv = cross_validate(pipe, X_train, y_train,
                        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed),
                        scoring=cv_scoring(mode), error_score=np.nan)
    cv_scores = {k: cv[f"test_{k}"] for k in cv_scoring(mode)}

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None

    rng = np.random.RandomState(seed)
    n = min(importance_sample, len(X_test))
    idx = rng.choice(len(X_test), size=n, replace=False)
    pi = permutation_importance(pipe, X_test.iloc[idx], np.asarray(y_test)[idx],
                                scoring="balanced_accuracy", n_repeats=3,
                                random_state=seed, n_jobs=None)
    importance = (pd.DataFrame({"Fitur": X_test.columns, "Importance": pi.importances_mean,
                                "Std": pi.importances_std})
                  .sort_values("Importance", ascending=False, ignore_index=True))

    return {
        "pipeline": pipe,
        "classes": list(pipe.classes_),
        "y_pred": y_pred,
        "y_proba": y_proba,
        "cv_scores": cv_scores,
        "cv_folds": folds,
        "importance": importance,
        "n_encoded_features": int(pipe.named_steps["prep"].transform(X_train.head(1)).shape[1]),
        "fit_seconds": time.perf_counter() - t0,
    }
