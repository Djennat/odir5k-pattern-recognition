"""Méthodes d'ensemble : XGBoost avec poids de classes et prédictions out-of-fold (stacking)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight


class BalancedXGB(BaseEstimator, ClassifierMixin):
    """XGBoost multi-classes avec pondération « balanced » des échantillons (classes déséquilibrées)."""

    def __init__(self, n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                 colsample_bytree=0.5, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        from xgboost import XGBClassifier
        self.classes_ = np.unique(y)
        self.m_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree, tree_method="hist",
            objective="multi:softprob", eval_metric="mlogloss", random_state=self.random_state,
            n_jobs=self.n_jobs)
        self.m_.fit(X, np.searchsorted(self.classes_, y),
                    sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def oof_predict_proba(estimator, X, y, groups, n_splits=5, seed=42, n_classes=8):
    """Probabilités out-of-fold sur le TRAIN (plis stratifiés ET groupés par patient, donc sans
    fuite entre les deux yeux d'un patient) + un modèle refit sur tout le train.
    Retourne (oof de forme (n, n_classes), modèle complet)."""
    oof = np.zeros((len(X), n_classes))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_i, va_i in sgkf.split(X, y, groups):
        m = clone(estimator).fit(X[tr_i], y[tr_i])
        oof[np.ix_(va_i, m.classes_)] = m.predict_proba(X[va_i])
    full = clone(estimator).fit(X, y)
    return oof, full


def proba_full(model, X, n_classes=8):
    """predict_proba avec toutes les colonnes de classes (au cas où une classe manque)."""
    out = np.zeros((len(X), n_classes))
    out[:, model.classes_] = model.predict_proba(X)
    return out
