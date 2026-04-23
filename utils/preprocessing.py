# =============================================================
#  utils/preprocessing.py — Projet 1 : HAR
#  Responsabilité : Normalisation, fenêtrage, encodage des labels
# =============================================================

import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import tensorflow as tf

# Import de notre configuration centrale
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import SEED, TEST_SIZE, VAL_SIZE, WINDOW_SIZE, STEP_SIZE


def normalize_features(X_train: np.ndarray, X_test: np.ndarray):
    """
    Normalisation Z-score (StandardScaler) sur les features.
    IMPORTANT : le scaler est ajusté UNIQUEMENT sur train,
    puis appliqué à test → évite le data leakage.

    Paramètres
    ----------
    X_train, X_test : np.ndarray

    Retourne
    --------
    X_train_scaled, X_test_scaled, scaler
    """
    scaler = StandardScaler()

    # fit_transform sur train = ajuster + transformer
    X_train_scaled = scaler.fit_transform(X_train)

    # transform seulement sur test = appliquer les paramètres du train
    X_test_scaled = scaler.transform(X_test)

    print(f"✓ Normalisation : moyenne≈0, std≈1 sur {X_train.shape[1]} features")
    return X_train_scaled, X_test_scaled, scaler


def normalize_signals(X_train: np.ndarray, X_test: np.ndarray):
    """
    Normalisation pour les signaux bruts (forme 3D).
    On normalise signal par signal (axe des features, axis=2).

    Paramètres
    ----------
    X_train : (n_samples, timesteps, n_signals)
    X_test  : (n_samples, timesteps, n_signals)
    """
    # Reshape pour StandardScaler : (n_samples * timesteps, n_signals)
    n_train, t, s = X_train.shape
    n_test = X_test.shape[0]

    scaler = StandardScaler()
    X_train_r = X_train.reshape(-1, s)
    X_test_r  = X_test.reshape(-1, s)

    X_train_scaled = scaler.fit_transform(X_train_r).reshape(n_train, t, s)
    X_test_scaled  = scaler.transform(X_test_r).reshape(n_test, t, s)

    print(f"✓ Signaux normalisés : forme {X_train_scaled.shape}")
    return X_train_scaled, X_test_scaled, scaler


def encode_labels(y: np.ndarray, n_classes: int):
    """
    Convertit les labels entiers en one-hot encoding.
    Ex : 3 → [0, 0, 0, 1, 0, 0]
    Nécessaire pour la fonction de perte categorical_crossentropy.

    Paramètres
    ----------
    y : np.ndarray de shape (n,) avec des entiers 0..n_classes-1
    n_classes : int

    Retourne
    --------
    np.ndarray de forme (n, n_classes)
    """
    return tf.keras.utils.to_categorical(y, num_classes=n_classes)


def create_validation_split(X_train, y_train):
    """
    Sépare le train en train + validation.
    La validation sert à suivre la performance PENDANT l'entraînement.

    Retourne : X_tr, X_val, y_tr, y_val
    """
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=VAL_SIZE,
        random_state=SEED,
        stratify=y_train  # garde les proportions de classes
    )
    print(f"✓ Split → Train: {X_tr.shape[0]} | Val: {X_val.shape[0]}")
    return X_tr, X_val, y_tr, y_val


def apply_sliding_window(X: np.ndarray, y: np.ndarray,
                          window_size: int = WINDOW_SIZE,
                          step: int = STEP_SIZE):
    """
    Fenêtrage glissant sur des séries temporelles 1D continues.
    Utilisé si on travaille avec des données de capteurs non pré-fenêtrées.

    Paramètres
    ----------
    X : (n_total_timesteps, n_features)
    y : (n_total_timesteps,) labels par pas de temps
    window_size : longueur de la fenêtre
    step : pas de glissement (chevauchement = window_size - step)

    Retourne
    --------
    X_windows : (n_windows, window_size, n_features)
    y_windows : (n_windows,) label majoritaire par fenêtre
    """
    X_windows, y_windows = [], []

    for start in range(0, len(X) - window_size + 1, step):
        end = start + window_size
        X_windows.append(X[start:end])
        # Label de la fenêtre = label le plus fréquent dans la fenêtre
        labels_in_window = y[start:end]
        y_windows.append(np.bincount(labels_in_window).argmax())

    X_windows = np.array(X_windows)   # (n_windows, window_size, n_features)
    y_windows = np.array(y_windows)   # (n_windows,)

    print(f"✓ Fenêtrage : {len(y_windows)} fenêtres de taille {window_size}")
    return X_windows, y_windows
