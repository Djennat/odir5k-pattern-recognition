"""Entraînement sklearn avec choix des hyperparamètres sur la VALIDATION (jamais sur le test)."""
import itertools

import numpy as np
from sklearn.metrics import f1_score


def grid(**kwargs):
    keys = list(kwargs)
    return [dict(zip(keys, v)) for v in itertools.product(*kwargs.values())]


def fit_select(make_model, param_grid, Xtr, ytr, Xva, yva, verbose=True):
    """Entraîne un modèle par combinaison sur train, garde celle au meilleur F1 macro sur val."""
    best = None
    for params in param_grid:
        m = make_model(**params).fit(Xtr, ytr)
        f1 = f1_score(yva, m.predict(Xva), average="macro", zero_division=0)
        if verbose:
            print(f"  {params} -> F1 macro val = {f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, params, m)
    return best  # (f1_val, params, modèle)
