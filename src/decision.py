"""Réglage de la règle de décision : biais additifs sur les log-probabilités par classe.

Un classifieur entraîné avec class_weight='balanced' sur-prédit les classes rares. Ajouter un biais b_c
à log p_c déplace le point de fonctionnement (compromis rappel/précision par classe). Les biais sont
réglés sur des prédictions out-of-fold (jamais sur le test)."""
import numpy as np
from sklearn.metrics import f1_score


def apply_bias(prob, bias):
    return (np.log(np.clip(prob, 1e-9, 1)) + np.asarray(bias)).argmax(1)


def tune_class_bias(prob, y, classes_to_tune=None, grid=None, n_rounds=3):
    """Montée par coordonnées : pour chaque classe, on cherche le biais qui maximise le F1 macro.
    classes_to_tune=[0] ne règle que la classe N (1 seul paramètre : plus robuste avec peu de données)."""
    C = prob.shape[1]
    grid = np.linspace(-1.5, 1.5, 31) if grid is None else grid
    classes_to_tune = list(range(C)) if classes_to_tune is None else classes_to_tune
    b = np.zeros(C)
    best = f1_score(y, apply_bias(prob, b), average="macro", zero_division=0)
    for _ in range(n_rounds):
        improved = False
        for c in classes_to_tune:
            for g in grid:
                t = b.copy(); t[c] = g
                s = f1_score(y, apply_bias(prob, t), average="macro", zero_division=0)
                if s > best + 1e-9:
                    best, b, improved = s, t, True
        if not improved:
            break
    return b, best


def screening_rates(y_true, y_pred, normal_idx=0):
    """Sensibilité et spécificité de « malade (toute classe sauf N) contre normal »."""
    dis_t, dis_p = np.asarray(y_true) != normal_idx, np.asarray(y_pred) != normal_idx
    sens = (dis_t & dis_p).sum() / max(1, dis_t.sum())
    spec = (~dis_t & ~dis_p).sum() / max(1, (~dis_t).sum())
    return float(sens), float(spec)


def bias_N_for_sensitivity(prob, y, target=0.90, grid=None):
    """Dépistage : parmi les biais sur la classe N, garde celui qui donne la MEILLEURE spécificité
    tout en atteignant une sensibilité (malade vs normal) >= target. Retourne (vecteur de biais, sens, spec)
    ou None si la cible n'est pas atteignable."""
    grid = np.linspace(-4, 4, 161) if grid is None else grid
    best = None
    for g in grid:
        b = np.zeros(prob.shape[1]); b[0] = g
        sens, spec = screening_rates(y, apply_bias(prob, b))
        if sens >= target and (best is None or spec > best[2]):
            best = (b, sens, spec)
    return best
