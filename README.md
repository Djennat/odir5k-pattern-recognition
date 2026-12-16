Classification de maladies oculaires sur fonds d'œil (ODIR-5K)

Projet du module Reconnaissance de Formes, Master 2 I2A, UMBB (Dr. Touazi Fayçal).

Pipeline complet : descripteurs classiques, représentations apprises (ResNet50, DINO), ensembles (bagging avec OOB, XGBoost, stacking hors-pli), recherche d'images (CBIR), fine-tuning, réglage du seuil de décision, évaluation avec intervalles de confiance et analyse d'erreurs.

Problème

Classer un œil en 8 classes à partir d'une photographie de fond d'œil : N (normal), D (diabète), G (glaucome), C (cataracte), A (DMLA), H (hypertension), M (myopie), O (autres).

Données
ODIR-5K (Kaggle : andrewmvd/ocular-disease-recognition-odir5k), licence « other » : usage académique, source à citer (ODIR-2019, Université de Pékin). Les images ne sont pas dans ce dépôt.
Les étiquettes officielles sont par patient. Nous reconstruisons une étiquette par œil à partir des mots-clés diagnostiques (accord de 96,8 % avec les étiquettes officielles) et gardons les yeux à un seul diagnostic : 5894 images.
Découpage unique, par patient, stratifié : 4101 train / 804 val / 989 test (data/split_eye.csv).
Prétraitement : recadrage des bords noirs, CLAHE (canal L de LAB), 224 × 224.
Résultats (test, 989 images)
Méthode	F1 macro (IC 95 %)	AUC macro
Descripteurs classiques + SVM	0,385 (0,347–0,416)	0,777
ResNet50 gelé + sonde linéaire	0,414 (0,378–0,445)	0,774
Stacking (5 modèles)	0,447 (0,415–0,476)	0,840
DINO ViT-S gelé + sonde linéaire	0,460 (0,426–0,491)	0,828
ResNet50 fine-tuné	0,572 (0,525–0,612)	0,861
DINO ViT-S fine-tuné	0,572 (0,534–0,608)	0,873
Ensemble des deux fine-tunés	0,617 (0,572–0,655)	0,887

Ensemble final : accuracy 0,679, kappa 0,507. Réglage du biais de la classe N pour une sensibilité cible (choisi sur la validation) : sensibilité 0,74 à 0,89 sur le test, au prix d'une spécificité de 0,69 à 0,36. Les méthodes d'ensemble sur caractéristiques gelées n'améliorent pas significativement la sonde linéaire DINO.

Protocole

Hyperparamètres, époques et biais choisis sur la validation (ou hors-pli) ; le test est lu une seule fois par méthode ; graines fixées ; intervalles de confiance par bootstrap ; différences testées par bootstrap apparié.

Structure
src/         code réutilisable (data, preprocess, features, baseline, embeddings, ensembles,
             retrieval, decision, evaluate)
notebooks/   A_classification_kaggle   : split, prétraitement, baseline, embeddings, sonde linéaire
             B_ensembles_cbir_kaggle   : bagging/OOB, XGBoost, stacking, CBIR, erreurs
             D_finetuning_kaggle       : fine-tuning, ensemble, réglage du seuil
scripts/     D_suite_rappel_et_graines.py (table sensibilité/spécificité), verifier_fichiers.py
tests/       tests du découpage, des métriques, des étiquettes par œil et du réglage des biais
configs/     hyperparamètres
data/        split_eye.csv (seul fichier de données versionné)
results/     petits fichiers CSV de résultats
report/      rapport (docx) et diapositives (pptx)
Reproduire (Kaggle)
Importer notebooks/A_classification_kaggle.ipynb, ajouter le dataset ODIR-5K (Add Input), activer GPU et Internet.
Exécuter A (crée split_eye.csv, le prétraitement et les embeddings), puis B, puis D.
En local : pip install -r requirements.txt puis python -m pytest tests.
Limites

Un seul découpage et une seule graine ; résolution 224 px ; mono-étiquette (497 yeux multi-pathologies écartés) ; hypertension : 13 images de test ; DINO pré-entraîné (pas d'auto-supervision propre aux fonds d'œil) ; pas de validation clinique.

Références

ODIR-2019 (Université de Pékin) ; Caron et al., DINO, ICCV 2021 ; He et al., ResNet, CVPR 2016 ; arXiv 2611.39106, 2512.10608, 2610.20671, 2207.07918 (voir le rapport).
