# =============================================================
#  config.py — Projet 1 : Reconnaissance d'Activités Humaines
#  Tous les hyperparamètres sont centralisés ici.
#  Pour modifier un réglage, NE PAS toucher aux autres fichiers,
#  tout passe par ce fichier.
# =============================================================

import os

# ----- Reproductibilité -------------------------------------
# Fixer la graine aléatoire garantit que les résultats sont
# identiques à chaque exécution → indispensable en recherche
SEED = 42

# ----- Chemins ----------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_RAW    = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC   = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
FIGURES_DIR = os.path.join(BASE_DIR, "results", "figures")
METRICS_DIR = os.path.join(BASE_DIR, "results", "metrics")

# ----- Dataset : UCI HAR ------------------------------------
# 561 features capteurs, 6 classes d'activités
# Fréquence d'échantillonnage : 50 Hz
N_CLASSES       = 6       # marche, course, assis, debout, monter, descendre
N_FEATURES      = 561     # features extraites par la lib d'origine
WINDOW_SIZE     = 128     # taille fenêtre temporelle (en pas de temps)
STEP_SIZE       = 64      # chevauchement 50% entre fenêtres

# Labels des classes (UCI HAR)
CLASS_NAMES = {
    1: "Marche",
    2: "Monter escaliers",
    3: "Descendre escaliers",
    4: "Assis",
    5: "Debout",
    6: "Allongé"
}

# ----- Prétraitement ----------------------------------------
TEST_SIZE       = 0.20    # 20% des données pour le test
VAL_SIZE        = 0.10    # 10% pour la validation
NORMALIZE       = True    # Normalisation StandardScaler

# ----- Entraînement (commun à tous les modèles) -------------
BATCH_SIZE      = 64
EPOCHS          = 50
LEARNING_RATE   = 0.001
OPTIMIZER       = "adam"  # "adam" | "sgd" | "rmsprop"
EARLY_STOPPING  = True
PATIENCE        = 10      # Nombre d'epochs sans amélioration avant arrêt

# ----- Architectures MLP ------------------------------------
MLP_HIDDEN_LAYERS   = [256, 128, 64]  # neurones par couche cachée
MLP_DROPOUT         = 0.3

# ----- Architecture CNN 1D ----------------------------------
CNN1D_FILTERS       = [64, 128]   # nombre de filtres par couche conv
CNN1D_KERNEL_SIZE   = 3
CNN1D_POOL_SIZE     = 2
CNN1D_DROPOUT       = 0.3

# ----- Architecture LSTM ------------------------------------
LSTM_UNITS          = [128, 64]   # neurones par couche LSTM
LSTM_DROPOUT        = 0.3
LSTM_RECURRENT_DROP = 0.2

# ----- Architecture GRU -------------------------------------
GRU_UNITS           = [128, 64]
GRU_DROPOUT         = 0.3
GRU_RECURRENT_DROP  = 0.2

# ----- Architecture CNN + LSTM (hybride) --------------------
HYBRID_CNN_FILTERS  = 64
HYBRID_CNN_KERNEL   = 3
HYBRID_LSTM_UNITS   = 128
HYBRID_DROPOUT      = 0.3

# ----- Colab ------------------------------------------------
# Ces paramètres aident à éviter les timeouts sur Colab CPU
VERBOSE             = 1    # 0 = silencieux, 1 = barre de progression
SAVE_BEST_ONLY      = True # Ne sauvegarder que le meilleur modèle
