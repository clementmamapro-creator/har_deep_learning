# =============================================================
#  src/models.py — Projet 1 : HAR
#  Définition des 5 architectures à comparer :
#    1. MLP     — Multilayer Perceptron
#    2. CNN 1D  — Réseau convolutif sur séries temporelles
#    3. LSTM    — Long Short-Term Memory
#    4. GRU     — Gated Recurrent Unit
#    5. CNN+LSTM — Architecture hybride
#
#  Toutes les architectures partagent :
#    - La même fonction de perte : categorical_crossentropy
#    - Le même optimiseur : Adam (configurable)
#    - La même métrique principale : accuracy
# =============================================================

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    N_CLASSES, LEARNING_RATE,
    MLP_HIDDEN_LAYERS, MLP_DROPOUT,
    CNN1D_FILTERS, CNN1D_KERNEL_SIZE, CNN1D_POOL_SIZE, CNN1D_DROPOUT,
    LSTM_UNITS, LSTM_DROPOUT, LSTM_RECURRENT_DROP,
    GRU_UNITS, GRU_DROPOUT, GRU_RECURRENT_DROP,
    HYBRID_CNN_FILTERS, HYBRID_CNN_KERNEL, HYBRID_LSTM_UNITS, HYBRID_DROPOUT
)


def build_mlp(input_shape: tuple) -> tf.keras.Model:
    """
    MLP — Multilayer Perceptron
    ===========================
    Architecture la plus simple : couches denses empilées.
    Avantage  : rapide, facile à comprendre.
    Limite    : ignore complètement l'ordre temporel des données.

    Paramètre
    ---------
    input_shape : (n_features,) — ex : (561,) pour UCI HAR features
    """
    model = models.Sequential(name="MLP")

    # Couche d'entrée
    model.add(layers.Input(shape=input_shape))

    # Couches cachées denses avec Dropout pour éviter le surapprentissage
    for units in MLP_HIDDEN_LAYERS:
        model.add(layers.Dense(units, activation="relu"))
        # Batch Normalization : stabilise l'entraînement
        model.add(layers.BatchNormalization())
        # Dropout : désactive aléatoirement des neurones → régularisation
        model.add(layers.Dropout(MLP_DROPOUT))

    # Couche de sortie : softmax → probabilité pour chaque classe
    model.add(layers.Dense(N_CLASSES, activation="softmax"))

    # Compilation
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",  # pour multi-classe one-hot
        metrics=["accuracy"]
    )
    return model


def build_cnn1d(input_shape: tuple) -> tf.keras.Model:
    """
    CNN 1D — Réseau Convolutif 1D
    ==============================
    Les filtres glissent le long de l'axe temporel et détectent
    des patterns locaux dans le signal (ex : pic d'accélération).
    Avantage  : capture les dépendances locales, très rapide.
    Limite    : fenêtre de contexte limitée à la taille du filtre.

    Paramètre
    ---------
    input_shape : (timesteps, n_signals) — ex : (128, 9)
    """
    model = models.Sequential(name="CNN_1D")
    model.add(layers.Input(shape=input_shape))

    # Blocs convolutifs : Conv1D → BatchNorm → MaxPool
    for n_filters in CNN1D_FILTERS:
        model.add(layers.Conv1D(
            filters=n_filters,
            kernel_size=CNN1D_KERNEL_SIZE,
            activation="relu",
            padding="same"  # 'same' = conserve la longueur temporelle
        ))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling1D(pool_size=CNN1D_POOL_SIZE))

    model.add(layers.Dropout(CNN1D_DROPOUT))

    # Aplatir les feature maps pour les couches denses
    model.add(layers.GlobalAveragePooling1D())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dense(N_CLASSES, activation="softmax"))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_lstm(input_shape: tuple) -> tf.keras.Model:
    """
    LSTM — Long Short-Term Memory
    ==============================
    Le LSTM maintient une mémoire à long terme grâce à ses portes
    (input, forget, output). Excellent pour les séquences longues.
    Avantage  : capture les dépendances temporelles à long terme.
    Limite    : plus lent à entraîner que CNN1D ou GRU.

    Paramètre
    ---------
    input_shape : (timesteps, n_features) — ex : (128, 9)
    """
    model = models.Sequential(name="LSTM")
    model.add(layers.Input(shape=input_shape))

    # Couches LSTM empilées
    # return_sequences=True : passe toute la séquence à la couche suivante
    # return_sequences=False : ne passe que le dernier état caché
    for i, units in enumerate(LSTM_UNITS):
        return_seq = (i < len(LSTM_UNITS) - 1)  # True sauf pour la dernière
        model.add(layers.LSTM(
            units=units,
            return_sequences=return_seq,
            dropout=LSTM_DROPOUT,               # Dropout sur les entrées
            recurrent_dropout=LSTM_RECURRENT_DROP  # Dropout sur les états
        ))

    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(N_CLASSES, activation="softmax"))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_gru(input_shape: tuple) -> tf.keras.Model:
    """
    GRU — Gated Recurrent Unit
    ===========================
    Version simplifiée du LSTM : seulement 2 portes (reset, update).
    Avantage  : plus rapide que LSTM, souvent performances comparables.
    Limite    : peut moins bien capturer les dépendances très longues.

    Paramètre
    ---------
    input_shape : (timesteps, n_features)
    """
    model = models.Sequential(name="GRU")
    model.add(layers.Input(shape=input_shape))

    for i, units in enumerate(GRU_UNITS):
        return_seq = (i < len(GRU_UNITS) - 1)
        model.add(layers.GRU(
            units=units,
            return_sequences=return_seq,
            dropout=GRU_DROPOUT,
            recurrent_dropout=GRU_RECURRENT_DROP
        ))

    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(N_CLASSES, activation="softmax"))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_cnn_lstm(input_shape: tuple) -> tf.keras.Model:
    """
    CNN + LSTM — Architecture Hybride
    ===================================
    Le CNN extrait des features locales du signal,
    puis le LSTM modélise leur évolution temporelle.
    C'est souvent le meilleur des deux mondes pour les HAR.
    Avantage  : combine extraction locale + mémoire longue durée.
    Limite    : plus de paramètres → entraînement plus long.

    Paramètre
    ---------
    input_shape : (timesteps, n_features)
    """
    model = models.Sequential(name="CNN_LSTM")
    model.add(layers.Input(shape=input_shape))

    # Bloc CNN : extraction de features temporelles locales
    model.add(layers.Conv1D(
        filters=HYBRID_CNN_FILTERS,
        kernel_size=HYBRID_CNN_KERNEL,
        activation="relu",
        padding="same"
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling1D(pool_size=2))
    model.add(layers.Dropout(HYBRID_DROPOUT))

    # Bloc LSTM : modélisation des dépendances temporelles
    model.add(layers.LSTM(
        units=HYBRID_LSTM_UNITS,
        return_sequences=False,
        dropout=LSTM_DROPOUT
    ))

    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(N_CLASSES, activation="softmax"))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# Dictionnaire utile pour itérer sur tous les modèles facilement
MODEL_BUILDERS = {
    "MLP"     : build_mlp,
    "CNN_1D"  : build_cnn1d,
    "LSTM"    : build_lstm,
    "GRU"     : build_gru,
    "CNN+LSTM": build_cnn_lstm,
}
