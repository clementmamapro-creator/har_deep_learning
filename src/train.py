# =============================================================
#  src/train.py — Projet 1 : HAR
#  Responsabilité : Entraîner tous les modèles et sauvegarder
#  les résultats (history, modèles, métriques)
# =============================================================

import os
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    SEED, EPOCHS, BATCH_SIZE, PATIENCE,
    EARLY_STOPPING, SAVE_BEST_ONLY,
    MODELS_DIR, METRICS_DIR
)
from src.models import MODEL_BUILDERS

# Fixer la graine pour la reproductibilité
tf.random.set_seed(SEED)
np.random.seed(SEED)


def get_callbacks(model_name: str) -> list:
    """
    Crée les callbacks Keras pour l'entraînement.

    Callbacks utilisés :
    - EarlyStopping     : arrête si la val_loss ne s'améliore plus
    - ModelCheckpoint   : sauvegarde le meilleur modèle automatiquement
    - ReduceLROnPlateau : réduit le LR si la val_loss stagne
    """
    callbacks = []
    save_path = os.path.join(MODELS_DIR, f"{model_name}_best.keras")

    if EARLY_STOPPING:
        callbacks.append(EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,  # revenir au meilleur état
            verbose=1
        ))

    callbacks.append(ModelCheckpoint(
        filepath=save_path,
        monitor="val_accuracy",
        save_best_only=SAVE_BEST_ONLY,
        verbose=0
    ))

    # Divise le LR par 2 après 5 epochs sans amélioration
    callbacks.append(ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    ))

    return callbacks


def train_one_model(model, model_name: str,
                    X_train, y_train, X_val, y_val) -> dict:
    """
    Entraîne un modèle unique et retourne son historique.

    Retourne
    --------
    dict avec history, temps d'entraînement, nb de paramètres
    """
    print(f"\n{'='*60}")
    print(f"  Entraînement : {model_name}")
    print(f"{'='*60}")
    print(f"  Paramètres : {model.count_params():,}")

    callbacks = get_callbacks(model_name)

    # Mesure du temps d'entraînement
    start_time = time.time()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.time() - start_time
    print(f"\n⏱️  Temps d'entraînement : {training_time:.1f}s")

    return {
        "history"       : history.history,
        "training_time" : round(training_time, 2),
        "n_params"      : model.count_params(),
        "epochs_run"    : len(history.history["loss"])
    }


def train_all_models(model_inputs: dict, X_train, y_train,
                     X_val, y_val) -> dict:
    """
    Entraîne tous les modèles définis dans MODEL_BUILDERS.

    Paramètres
    ----------
    model_inputs : dict {model_name: input_shape}
        Chaque modèle peut avoir une forme d'entrée différente
        (ex: MLP sur features 1D, LSTM sur signaux 3D)

    Retourne
    --------
    dict {model_name: résultats}
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    all_results = {}

    for name, builder in MODEL_BUILDERS.items():
        input_shape = model_inputs[name]
        model = builder(input_shape)

        results = train_one_model(
            model, name,
            X_train[name], y_train,
            X_val[name], y_val
        )
        all_results[name] = results

    # Sauvegarder toutes les histories en JSON pour analyse ultérieure
    history_path = os.path.join(METRICS_DIR, "training_histories.json")
    with open(history_path, "w") as f:
        # Convertir numpy → Python natif pour la sérialisation JSON
        serializable = {
            name: {
                k: [float(v) for v in vals]
                for k, vals in res["history"].items()
            }
            for name, res in all_results.items()
        }
        json.dump(serializable, f, indent=2)

    print(f"\n✓ Histories sauvegardées dans : {history_path}")
    return all_results
