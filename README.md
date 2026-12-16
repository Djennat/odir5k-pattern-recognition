# Classification de maladies oculaires sur fonds d'œil (ODIR-5K)

> **Projet du module Reconnaissance de Formes** — Master 2 I2A, Université M'hamed Bougara de Boumerdès (UMBB)

Pipeline complet de reconnaissance de formes : descripteurs classiques, représentations apprises (**ResNet50**, **DINO ViT-S**), méthodes d'ensemble (bagging avec OOB, XGBoost, stacking hors-pli), recherche d'images par le contenu (**CBIR**), fine-tuning, réglage du seuil de décision, évaluation statistique avec intervalles de confiance et analyse d'erreurs.

---

## Table des matières
1. [Problème et classes cibles](#1-problème-et-classes-cibles)
2. [Données et prétraitement](#2-données-et-prétraitement)
3. [Résultats expérimentaux](#3-résultats-expérimentaux)
4. [Protocole expérimental](#4-protocole-expérimental)
5. [Architecture du dépôt](#5-architecture-du-dépôt)
6. [Reproduire les expériences](#6-reproduire-les-expériences)
7. [Limites](#7-limites)
8. [Références](#8-références)

---

## 1. Problème et classes cibles

L'objectif est de classer automatiquement une photographie de fond d'œil parmi **8 catégories diagnostiques** :

| Code | Pathologie / Catégorie |
| :---: | :--- |
| **N** | Normal (fond d'œil sain) |
| **D** | Diabète (rétinopathie diabétique) |
| **G** | Glaucome |
| **C** | Cataracte |
| **A** | DMLA (Dégénérescence Maculaire Liée à l'Âge) |
| **H** | Hypertension (rétinopathie hypertensive) |
| **M** | Myopie pathologique |
| **O** | Autres anomalies / pathologies |

---

## 2. Données et prétraitement

* **Source :** [ODIR-5K sur Kaggle](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) (*ODIR-2019, Université de Pékin*, licence « other » — usage académique uniquement ; les images ne sont pas incluses dans ce dépôt).
* **Reconstruction par œil :** Les étiquettes officielles étant fournies par patient, une étiquette par œil est reconstruite à partir des mots-clés diagnostiques (**96,8 % d'accord** avec les annotations officielles). En conservant uniquement les yeux mono-diagnostic, le jeu retenu comprend **5 894 images**.
* **Découpage sans fuite de données :** Partitionnement unique stratifié **par patient** (`data/split_eye.csv`) :
  * **Train :** 4 101 images
  * **Validation :** 804 images
  * **Test :** 989 images
* **Prétraitement :** Recadrage automatique des bords noirs, amélioration locale du contraste par **CLAHE** sur le canal $L$ de l'espace **LAB**, puis redimensionnement en **224 × 224**.

---

## 3. Résultats expérimentaux

### Performances sur le jeu de test (989 images)

| Méthode | F1 macro (IC 95 %) | AUC macro |
| :--- | :---: | :---: |
| Descripteurs classiques + SVM | 0,385 (0,347–0,416) | 0,777 |
| ResNet50 gelé + sonde linéaire | 0,414 (0,378–0,445) | 0,774 |
| Stacking (5 modèles) | 0,447 (0,415–0,476) | 0,840 |
| DINO ViT-S gelé + sonde linéaire | 0,460 (0,426–0,491) | 0,828 |
| ResNet50 fine-tuné | 0,572 (0,525–0,612) | 0,861 |
| DINO ViT-S fine-tuné | 0,572 (0,534–0,608) | 0,873 |
| **Ensemble des deux fine-tunés** | **0,617 (0,572–0,655)** | **0,887** |

### Faits marquants
* **Ensemble final (ResNet50 + DINO ViT-S fine-tunés) :** Accuracy de **0,679** et coefficient $\kappa$ de Cohen de **0,507**.
* **Réglage du seuil (classe N) :** L'ajustement du biais sur la classe *Normal* (calibré sur la validation pour atteindre une sensibilité cible) fait passer la sensibilité sur le test de **0,74 à 0,89**, au prix d'une baisse de spécificité de **0,69 à 0,36**.
* **Caractéristiques gelées vs. fine-tuning :** Les méthodes d'ensemble appliquées aux représentations gelées n'améliorent pas significativement la sonde linéaire sur DINO ViT-S, tandis que le fine-tuning conjoint apporte un gain net (+0,157 de F1 macro).

---

## 4. Protocole expérimental

* **Prévention des fuites de données :** Les hyperparamètres, le nombre d'époques et les biais de décision sont sélectionnés exclusivement sur le jeu de validation (ou par validation croisée hors-pli) ; le jeu de test n'est évalué qu'une seule fois par méthode.
* **Reproductibilité et rigueur statistique :** Graines aléatoires fixées, intervalles de confiance à 95 % estimés par **bootstrap**, et écarts entre modèles testés par **bootstrap apparié**.

---

## 5. Architecture du dépôt

```text
├── src/             # Code réutilisable (data, preprocess, features, baseline, embeddings,
│                    #   ensembles, retrieval, decision, evaluate)
├── notebooks/
│   ├── A_classification_kaggle.ipynb   # Split, prétraitement, baseline, embeddings, sonde linéaire
│   ├── B_ensembles_cbir_kaggle.ipynb   # Bagging/OOB, XGBoost, stacking, CBIR, analyse d'erreurs
│   └── D_finetuning_kaggle.ipynb       # Fine-tuning, ensemble final, réglage du seuil
├── scripts/
│   ├── D_suite_rappel_et_graines.py    # Table sensibilité / spécificité et stabilité aux graines
│   └── verifier_fichiers.py            # Vérification de l'intégrité des fichiers et artefacts
├── tests/           # Tests unitaires (découpage, métriques, étiquettes par œil, réglage des biais)
├── configs/         # Fichiers de configuration et hyperparamètres
├── data/
│   └── split_eye.csv                   # Seul fichier de données versionné
├── results/         # Résultats expérimentaux synthétiques (CSV)
└── report/          # Rapport technique (.docx) et diapositives de soutenance (.pptx)
