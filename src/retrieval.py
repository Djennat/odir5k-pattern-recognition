"""Recherche d'images par le contenu (CBIR) : distances et métriques de récupération."""
import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize


def pairwise_dist(Q, G, metric="cosine"):
    """Matrice de distances (n_requêtes, n_galerie). metric : cosine, euclidean, manhattan."""
    if metric == "cosine":
        return 1.0 - normalize(Q) @ normalize(G).T
    return pairwise_distances(Q, G, metric=metric)


def retrieval_metrics(D, yq, yg, ks=(1, 5, 10), ap_depth=50):
    """Precision@k, Precision@k moyennée par classe (insensible au déséquilibre) et mAP@ap_depth.
    Une image récupérée est « pertinente » si elle a la même classe que la requête."""
    depth = max(max(ks), ap_depth)
    order = np.argsort(D, axis=1)[:, :depth]
    rel = (yg[order] == yq[:, None]).astype(float)
    out = {}
    for k in ks:
        pk = rel[:, :k].mean(1)
        out[f"P@{k}"] = pk.mean()
        out[f"macroP@{k}"] = np.mean([pk[yq == c].mean() for c in np.unique(yq)])
    n_rel = np.array([(yg == c).sum() for c in yq])
    prec = np.cumsum(rel, 1) / np.arange(1, depth + 1)
    ap = (prec[:, :ap_depth] * rel[:, :ap_depth]).sum(1) / np.maximum(1, np.minimum(n_rel, ap_depth))
    out[f"mAP@{ap_depth}"] = ap.mean()
    return out, order


def chance_precision(yg, yq):
    """Précision attendue d'un tirage au hasard : somme_c P(requête=c) * P(galerie=c)."""
    cls = np.union1d(yg, yq)
    return float(sum((yq == c).mean() * (yg == c).mean() for c in cls))
