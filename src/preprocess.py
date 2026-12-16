"""Prétraitement des fonds d'oeil : auto-crop des bords noirs, resize, CLAHE.
Repris de votre notebook de l'an dernier, avec les erreurs silencieuses rendues visibles."""
import os

import cv2
import numpy as np
from tqdm import tqdm


def preprocess_retina_image(image_path, size=224, black_thresh=7, clip_limit=3.0):
    image = cv2.imread(image_path)
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = gray > black_thresh
    if not np.any(mask):
        return None
    image = image[np.ix_(mask.any(1), mask.any(0))]
    image = cv2.resize(image, (size, size))
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def preprocess_folder(filenames, src_dir, dst_dir, size=224, overwrite=False):
    """Traite une liste de fichiers. Retourne (nb traités, nb déjà présents, liste des échecs).
    Si le total traité est ~0 alors que la liste est longue, c'est que tout existait déjà."""
    os.makedirs(dst_dir, exist_ok=True)
    done = skipped = 0
    failed = []
    for f in tqdm(filenames):
        dst = os.path.join(dst_dir, f)
        if os.path.exists(dst) and not overwrite:
            skipped += 1
            continue
        img = preprocess_retina_image(os.path.join(src_dir, f), size=size)
        if img is None:
            failed.append(f)
            continue
        cv2.imwrite(dst, img)
        done += 1
    print(f"Traitées : {done} | déjà présentes : {skipped} | échecs : {len(failed)}")
    return done, skipped, failed
