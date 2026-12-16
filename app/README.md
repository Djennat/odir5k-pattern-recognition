# Application Streamlit — ODIR-5K (Classification & CBIR sur Fonds d'Œil)

> **Démonstrateur interactif du projet Reconnaissance de Formes** — Master 2 I2A, Université M'hamed Bougara de Boumerdès (UMBB) — Groupe 13

Interface interactive développée avec **Streamlit** permettant de visualiser le jeu de données **ODIR-5K** (étiquetage par œil et découpage sans fuite par patient), de tester en direct le pipeline de prétraitement d'images rétiniennes (recadrage automatique des bords noirs et **CLAHE** sur le canal $L$ de l'espace **LAB**), et d'explorer les résultats expérimentaux (classification, méthodes d'ensemble, matrice de confusion, réglage du seuil de décision et **CBIR**).

---

## Fonctionnalités

* **1. Données & Découpage :** Répartition des **5 894 images** mono-étiquette sur **3 204 patients** (`4 101` train / `804` validation / `989` test via `StratifiedGroupKFold` groupé par patient) et notes méthodologiques.
* **2. Prétraitement Interactif :** Importation d'une image de fond d'œil (`.jpg`, `.jpeg`, `.png`) ou utilisation d'une image rétinienne synthétique intégrée, réglage dynamique du seuil de recadrage des bords noirs et du paramètre `clipLimit` de **CLAHE** (`224 × 224`), et aperçu du vecteur de descripteurs classiques extraits.
* **3. Résultats & Ensembles :** Comparaison des performances sur le jeu de test (`F1 macro`, intervalles de confiance à 95 %, `AUC macro`) entre descripteurs classiques, représentations gelées (`ResNet50`, `DINO ViT-S`), ensembles (`Stacking`, `Bagging`, `XGBoost`) et modèles *fine-tunés* (**0,617** de F1 macro et **0,887** d'AUC macro pour l'ensemble final), avec chargement optionnel de fichiers CSV (`results_eye.csv` / `results_eye_B.csv`).
* **4. Erreurs & Seuil (Classe N) :** Matrice de confusion normalisée de l'ensemble final et courbe de compromis sensibilité / spécificité lors de l'ajustement du biais sur la classe *Normal*.
* **5. CBIR (Similarité) :** Synthèse des performances de recherche d'images par le contenu (`P@10`, `macro P@10`) avec chargement optionnel de `cbir_results.csv`.

---

## Installation et lancement en local

1. **Installer les dépendances :**
   ```bash
   pip install -r requirements_streamlit.txt
   python -m streamlit run app.py
   ```
