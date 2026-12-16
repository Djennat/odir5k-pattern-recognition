"""Métriques d'évaluation communes à TOUTES les méthodes (même split, mêmes métriques)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score)


def classification_metrics(y_true, y_pred, y_prob=None, n_classes=None):
    """y_prob : matrice (n, C) de probabilités (optionnelle, pour l'AUC)."""
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }
    if y_prob is not None:
        try:
            C = n_classes or y_prob.shape[1]
            present = np.unique(y_true)
            # AUC one-vs-rest sur les classes présentes dans y_true
            m["auc_ovr"] = roc_auc_score(
                y_true, y_prob[:, present] / y_prob[:, present].sum(1, keepdims=True),
                multi_class="ovr", average="macro", labels=present)
        except ValueError:
            m["auc_ovr"] = float("nan")
    return m


def per_class_report(y_true, y_pred, class_names):
    rep = classification_report(y_true, y_pred, labels=list(range(len(class_names))),
                                target_names=class_names, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


def confusion(y_true, y_pred, n_classes):
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def plot_confusion(cm, class_names, normalize=True, title="Matrice de confusion", ax=None):
    import matplotlib.pyplot as plt
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1) if normalize else cm
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.set_title(title)
    for i in range(cmn.shape[0]):
        for j in range(cmn.shape[1]):
            ax.text(j, i, f"{cmn[i, j]:.2f}" if normalize else int(cmn[i, j]),
                    ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black")
    return ax


def bootstrap_ci(metric_fn, y_true, y_pred, n_boot=1000, alpha=0.05, seed=42):
    """Intervalle de confiance à (1-alpha) par bootstrap sur les images du test.
    metric_fn(y_true, y_pred) -> float."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    vals = [metric_fn(y_true[i], y_pred[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(metric_fn(y_true, y_pred)), (float(np.quantile(vals, alpha / 2)),
                                              float(np.quantile(vals, 1 - alpha / 2)))


def paired_bootstrap_diff(metric_fn, y_true, pred_a, pred_b, n_boot=1000, seed=42):
    """Différence de métrique (A - B) sur les MÊMES images rééchantillonnées.
    Retourne (différence observée, IC 95 %, part des rééchantillons où A <= B)."""
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    n = len(y_true)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(metric_fn(y_true[i], pred_a[i]) - metric_fn(y_true[i], pred_b[i]))
    obs = metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b)
    return float(obs), (float(np.quantile(d, .025)), float(np.quantile(d, .975))), float(np.mean(np.array(d) <= 0))


# ---------- Segmentation (U-Net sur FIVES) ----------
def dice_score(pred, target, eps=1e-7):
    pred, target = np.asarray(pred).astype(bool), np.asarray(target).astype(bool)
    inter = (pred & target).sum()
    return (2 * inter + eps) / (pred.sum() + target.sum() + eps)


def iou_score(pred, target, eps=1e-7):
    pred, target = np.asarray(pred).astype(bool), np.asarray(target).astype(bool)
    inter = (pred & target).sum()
    return (inter + eps) / ((pred | target).sum() + eps)


def log_result(path, name, metrics, split="test"):
    """Ajoute (ou remplace) la ligne d'une méthode dans le tableau final results.csv."""
    import os
    row = pd.DataFrame([{"method": name, "split": split, **metrics}])
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~((old["method"] == name) & (old["split"] == split))]
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(path, index=False)
    return row
