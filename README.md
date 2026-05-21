# Projet 1 — Reconnaissance d'Activités Humaines (HAR)

**Clément Ferry MAMA** — Etudiant en Data Engineering

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/clementmamapro-creator/har_deep_learning/blob/main/notebooks/projet_1_complet.ipynb)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-orange)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20HAR-green)

---

## Objectif

Identifier automatiquement une activité humaine parmi 6 classes à partir des signaux de capteurs d'un smartphone (accéléromètre et gyroscope à 50 Hz).

---

## Dataset — UCI HAR

| Critère | Détail |
|---------|--------|
| Source | UCI Machine Learning Repository |
| URL | https://archive.ics.uci.edu/dataset/240 |
| Taille | 10 299 échantillons |
| Capteurs | Accéléromètre + Gyroscope, 9 signaux, 50 Hz |
| Fenêtre | 128 pas de temps = 2.56 secondes |
| Classes | 6 activités |
| Téléchargement | Automatique dans le notebook |

**Classes :**

| Label | Activité |
|-------|----------|
| 0 | Marche |
| 1 | Monter les escaliers |
| 2 | Descendre les escaliers |
| 3 | Assis |
| 4 | Debout |
| 5 | Allongé |

**Justification du choix :** UCI HAR est une référence académique avec plus de 4 000 citations, des données propres et bien étiquetées, un téléchargement automatique intégré, et une taille adaptée à Google Colab CPU. WISDM a été écarté en raison de labels moins fiables.

---

## Structure du projet

```
har_deep_learning/
├── config.py                          # Hyperparamètres centralisés
├── requirements.txt                   # Dépendances Python
├── README.md
├── EXPLICATION_CODE_ENTRETIENS.docx   # Guide ligne par ligne + entretiens
│
├── notebooks/
│   └── projet_1_complet.ipynb        # Notebook principal — 28 cellules
│
├── src/
│   ├── models.py                      # 5 architectures commentées
│   ├── train.py                       # Pipeline d'entraînement
│   └── evaluate.py                    # Métriques et visualisations
│
├── utils/
│   ├── data_loader.py                 # Téléchargement et chargement UCI HAR
│   └── preprocessing.py              # Normalisation, fenêtrage, encodage
│
├── models/                            # Modèles .keras sauvegardés
│
└── results/
    ├── figures/                       # Courbes, matrices de confusion
    └── metrics/                       # Tableau CSV comparatif
```

---

## Modèles comparés

| Modèle | Entrée | Description |
|--------|--------|-------------|
| MLP | Features (561,) | Baseline — ignore l'ordre temporel |
| CNN 1D | Signaux (128, 9) | Détecte des patterns locaux dans le signal |
| LSTM | Signaux (128, 9) | Mémoire longue durée via 3 portes |
| GRU | Signaux (128, 9) | LSTM simplifié, plus rapide |
| CNN + LSTM | Signaux (128, 9) | Extraction locale + mémoire temporelle |

---

## Résultats

*Tableau complété après exécution du notebook.*

| Modèle | Accuracy | F1-score | ROC-AUC | Temps (s) | Paramètres |
|--------|----------|----------|---------|-----------|------------|
| MLP | — | — | — | — | — |
| CNN 1D | — | — | — | — | — |
| LSTM | — | — | — | — | — |
| GRU | — | — | — | — | — |
| CNN + LSTM | — | — | — | — | — |

---

## Métriques d'évaluation utilisées

- **Accuracy** : pourcentage de prédictions correctes
- **Precision** : qualité des prédictions positives
- **Recall** : capacité à détecter tous les positifs
- **F1-score** : moyenne harmonique Precision / Recall
- **ROC-AUC** : aire sous la courbe ROC (One-vs-Rest)
- **Temps d'entraînement** : en secondes
- **Nombre de paramètres** : complexité du modèle

---

## Lancement sur Google Colab

1. Cliquer le badge **Open in Colab** en haut de cette page
2. Exécuter toutes les cellules dans l'ordre (`Exécution > Tout exécuter`)
3. Le dataset UCI HAR se télécharge automatiquement
4. Les résultats sont sauvegardés dans `results/`

---

## Installation locale

```bash
git clone https://github.com/clementmamapro-creator/har_deep_learning.git
cd har_deep_learning
pip install -r requirements.txt
```

---

## Framework : TensorFlow / Keras

---

*Projet réalisé dans le cadre de mon apprentissage — 2025/2026*
