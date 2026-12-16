"""Chargement d'ODIR-5K et split train/val/test PAR PATIENT (sans fuite).

Hypothèse sur le CSV (full_df.csv de Kaggle, d'après votre notebook) :
colonnes 'ID', 'filename' et les 8 colonnes binaires N, D, G, C, A, H, M, O.
Une ligne = une image (un oeil). Les deux yeux d'un patient ont le même ID.
"""
import collections
import os
import random
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ["N", "D", "G", "C", "A", "H", "M", "O"]
CLASS_NAMES = {
    "N": "Normal", "D": "Diabète", "G": "Glaucome", "C": "Cataracte",
    "A": "DMLA", "H": "Hypertension", "M": "Myopie", "O": "Autres",
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_odir(csv_path, img_dir=None, single_label=True, verbose=True):
    """Retourne un DataFrame propre : patient_id, filename, label, label_idx.

    single_label=True : on garde les images avec exactement UNE maladie
    (tâche multi-classes à 8 classes). Les cas multi-labels sont écartés
    et comptés dans le rapport affiché.
    img_dir : si fourni, on retire les lignes dont l'image n'existe pas.
    """
    df = pd.read_csv(csv_path)
    missing = [c for c in ["ID", "filename"] + CLASSES if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes absentes du CSV : {missing}. "
                       f"Colonnes disponibles : {df.columns.tolist()}")

    n0 = len(df)
    df["n_labels"] = df[CLASSES].sum(axis=1)
    if single_label:
        df = df[df["n_labels"] == 1]
    n_multi = n0 - len(df)

    df = df.assign(
        patient_id=df["ID"],
        label=df[CLASSES].idxmax(axis=1),
    )
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})

    n_missing = 0
    if img_dir is not None:
        exists = df["filename"].apply(lambda f: os.path.exists(os.path.join(img_dir, f)))
        n_missing = int((~exists).sum())
        df = df[exists]

    if verbose:
        print(f"Lignes CSV : {n0} | écartées multi-labels/sans label : {n_multi} "
              f"| image introuvable : {n_missing} | gardées : {len(df)}")
        print(f"Patients : {df['patient_id'].nunique()} | "
              f"noms de fichiers uniques : {df['filename'].nunique()}")
    keep = ["patient_id", "filename", "label", "label_idx"]
    for extra in ["Patient Age", "Patient Sex"]:
        if extra in df.columns:
            keep.append(extra)
    return df[keep].reset_index(drop=True)


def make_split(df, seed=42, n_folds=6, out_csv=None):
    """Split train/val/test stratifié par classe ET groupé par patient.

    Environ 70% / 15% / 15% : 1 pli sur `n_folds` pour le test, puis 1 pli sur
    `n_folds` du reste pour la validation. Un patient n'apparaît que dans UN split.
    À faire UNE SEULE FOIS : sauvegardez le CSV et rechargez-le ensuite.
    """
    df = df.copy()
    df["split"] = "train"

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(df, df["label_idx"], groups=df["patient_id"]))
    df.loc[df.index[test_idx], "split"] = "test"

    rest = df.iloc[rest_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    tr_idx, val_idx = next(sgkf2.split(rest, rest["label_idx"], groups=rest["patient_id"]))
    df.loc[rest.index[val_idx], "split"] = "val"

    check_no_leakage(df)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def check_no_leakage(df):
    """Lève une erreur si un patient ou un fichier est dans deux splits."""
    sets = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in ["train", "val", "test"]}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        inter = sets[a] & sets[b]
        assert not inter, f"FUITE : {len(inter)} patients communs à {a} et {b}"
    dup = df.groupby("filename")["split"].nunique()
    assert (dup <= 1).all(), "FUITE : un même fichier est dans plusieurs splits"
    return True


def class_distribution(df):
    """Tableau (classes x splits) pour le rapport."""
    t = pd.crosstab(df["label"], df["split"])
    return t.reindex(CLASSES).fillna(0).astype(int)


# ---------------------------------------------------------------------------
# Étiquettes PAR ŒIL à partir des mots-clés de diagnostic (Left/Right-Diagnostic Keywords)
# ---------------------------------------------------------------------------
# Les colonnes N, D, G, ... d'ODIR sont des étiquettes de PATIENT : l'oeil sain d'un patient
# diabétique est étiqueté « D ». On reconstruit donc une étiquette par oeil.
# Règles : le premier motif trouvé dans le mot-clé donne la classe ; sinon « O » (autres).
KEYWORD_RULES = [
    ("normal fundus", "N"),
    ("glaucoma", "G"),                       # inclut « suspected glaucoma »
    ("cataract", "C"),
    ("age-related macular degeneration", "A"),
    ("hypertensive retinopathy", "H"),
    ("myopia", "M"),                         # « pathological myopia », « myopia retinopathy »
    ("diabetic retinopathy", "D"),
    ("proliferative retinopathy", "D"),      # « (non)proliferative retinopathy »
]
# Images inexploitables (qualité) : écartées
KEYWORD_EXCLUDE = ["low image quality", "image offset", "anterior segment",
                   "no fundus", "optic disk photographically invisible"]
_SPLIT_KW = re.compile(r"[，,;；]")


def keywords_to_classes(text):
    """'moderate non proliferative retinopathy，drusen' -> ({'D', 'O'}, False).
    Retourne (ensemble de classes, image_exclue)."""
    classes, excluded = set(), False
    if not isinstance(text, str):
        return classes, excluded
    for k in _SPLIT_KW.split(text):
        k = k.strip().lower()
        if not k:
            continue
        if any(e in k for e in KEYWORD_EXCLUDE):
            excluded = True
            continue
        for pat, c in KEYWORD_RULES:
            if pat in k:
                classes.add(c)
                break
        else:
            classes.add("O")
    return classes, excluded


def eye_mapping_agreement(df_raw, top=8):
    """Vérifie notre correspondance mots-clés -> classes contre les étiquettes officielles
    (colonnes N..O, niveau patient). Pour un patient : union des classes des deux yeux
    (sans « N » si l'autre oeil est malade) doit égaler l'ensemble officiel.
    Retourne (taux d'accord, Counter des désaccords les plus fréquents)."""
    g = df_raw.groupby("ID").first()
    ok, bad = 0, collections.Counter()
    for _, r in g.iterrows():
        mine = (keywords_to_classes(r["Left-Diagnostic Keywords"])[0]
                | keywords_to_classes(r["Right-Diagnostic Keywords"])[0])
        if len(mine) > 1:
            mine.discard("N")
        off = {c for c in CLASSES if r[c] == 1}
        if mine == off:
            ok += 1
        else:
            bad[(tuple(sorted(mine)), tuple(sorted(off)))] += 1
    return ok / len(g), bad.most_common(top)


def load_odir_per_eye(csv_path, img_dir=None, verbose=True):
    """Comme load_odir, mais l'étiquette de chaque image vient des mots-clés de SON oeil.
    On garde les images dont l'oeil a exactement une classe et n'est pas exclu."""
    df = pd.read_csv(csv_path)
    need = ["ID", "filename", "Left-Diagnostic Keywords", "Right-Diagnostic Keywords"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes absentes : {missing}")
    n0 = len(df)
    eye = np.where(df["filename"].str.contains("_left"), "left",
                   np.where(df["filename"].str.contains("_right"), "right", "?"))
    kw = np.where(eye == "left", df["Left-Diagnostic Keywords"], df["Right-Diagnostic Keywords"])
    parsed = [keywords_to_classes(t) for t in kw]
    n_unknown_eye = int((eye == "?").sum())
    keep = np.array([(len(c) == 1) and (not ex) and e != "?" for (c, ex), e in zip(parsed, eye)])
    n_excl = sum(ex for _, ex in parsed)
    n_multi = sum((len(c) > 1) and not ex for c, ex in parsed)

    out = pd.DataFrame({
        "patient_id": df["ID"], "filename": df["filename"], "eye": eye,
        "label": [next(iter(c)) if len(c) == 1 else None for c, _ in parsed],
    })[keep]
    out["label_idx"] = out["label"].map({c: i for i, c in enumerate(CLASSES)})
    n_missing = 0
    if img_dir is not None:
        exists = out["filename"].apply(lambda f: os.path.exists(os.path.join(img_dir, f)))
        n_missing = int((~exists).sum())
        out = out[exists]
    if verbose:
        print(f"Images CSV : {n0} | exclues (qualité) : {n_excl} | multi-maladies sur l'oeil : {n_multi} "
              f"| oeil inconnu : {n_unknown_eye} | introuvables : {n_missing} | gardées : {len(out)}")
        print(f"Patients : {out['patient_id'].nunique()}")
    return out.reset_index(drop=True)
