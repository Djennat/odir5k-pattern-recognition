"""Descripteurs classiques (baseline) : couleur, texture (LBP, GLCM), forme/contours (HOG)."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from tqdm import tqdm


def extract_handcrafted(img_bgr, size=128):
    """Vecteur de descripteurs pour une image de fond d'oeil (BGR, uint8)."""
    img = cv2.resize(img_bgr, (size, size))
    feats = []

    # 1. Couleur : histogrammes HSV (16 classes par canal) + moyenne/écart-type en LAB
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for ch, rng in enumerate([(0, 180), (0, 256), (0, 256)]):
        h = cv2.calcHist([hsv], [ch], None, [16], list(rng)).ravel()
        feats.append(h / (h.sum() + 1e-8))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    feats.append(lab.mean(0)); feats.append(lab.std(0))

    # Le canal vert est le plus contrasté pour les vaisseaux et les lésions
    green = img[:, :, 1]

    # 2. Texture : LBP uniforme (P=8, R=1) -> 10 classes
    lbp = local_binary_pattern(green, 8, 1, method="uniform")
    h = np.bincount(lbp.astype(int).ravel(), minlength=10)[:10].astype(np.float32)
    feats.append(h / (h.sum() + 1e-8))

    # 3. Texture : GLCM (32 niveaux, 2 distances, 4 angles), moyennée sur les angles
    g32 = (green // 8).astype(np.uint8)
    glcm = graycomatrix(g32, distances=[1, 3],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    for p in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        feats.append(graycoprops(glcm, p).mean(axis=1))  # une valeur par distance

    # 4. Forme / contours : HOG (cellules 32x32 -> 324 valeurs pour size=128)
    feats.append(hog(green, orientations=9, pixels_per_cell=(32, 32),
                     cells_per_block=(2, 2), feature_vector=True))

    return np.concatenate([np.asarray(f, dtype=np.float32).ravel() for f in feats])


def extract_all(paths, size=128):
    out = []
    for p in tqdm(paths):
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(p)
        out.append(extract_handcrafted(img, size))
    return np.stack(out)
