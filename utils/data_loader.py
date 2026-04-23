# =============================================================
#  utils/data_loader.py — Projet 1 : HAR
#  Responsabilité : Télécharger et charger le dataset UCI HAR
#
#  Dataset choisi : UCI HAR (Human Activity Recognition)
#  Justification :
#    ✓ Référence académique mondiale (+ de 4000 citations)
#    ✓ Propre, bien documenté, labels de qualité
#    ✓ 10 299 échantillons — suffisant pour comparer les modèles
#    ✓ Gratuit et téléchargeable automatiquement
#    ✓ Format idéal pour fenêtrage temporel
#    ✗ Alternatif rejeté WISDM : moins structuré, labels moins fiables
# =============================================================

import os
import zipfile
import requests
import numpy as np
import pandas as pd
from tqdm import tqdm

# URL officielle du dataset UCI HAR
UCI_HAR_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00240/UCI%20HAR%20Dataset.zip"
)


def download_uci_har(dest_folder: str) -> str:
    """
    Télécharge et extrait le dataset UCI HAR si absent.

    Paramètres
    ----------
    dest_folder : str
        Dossier de destination (data/raw)

    Retourne
    --------
    str : chemin vers le dossier extrait
    """
    zip_path = os.path.join(dest_folder, "UCI_HAR.zip")
    extract_path = os.path.join(dest_folder, "UCI HAR Dataset")

    # Si déjà téléchargé, on saute l'étape
    if os.path.exists(extract_path):
        print(f"✓ Dataset déjà présent dans : {extract_path}")
        return extract_path

    os.makedirs(dest_folder, exist_ok=True)
    print("⏳ Téléchargement du dataset UCI HAR...")

    # Téléchargement en streaming pour ne pas saturer la RAM
    response = requests.get(UCI_HAR_URL, stream=True)
    total_size = int(response.headers.get("content-length", 0))

    with open(zip_path, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc="UCI HAR"
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))

    # Extraction du ZIP
    print("📦 Extraction en cours...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(dest_folder)

    os.remove(zip_path)  # Supprimer le ZIP pour économiser l'espace
    print(f"✓ Dataset extrait dans : {extract_path}")
    return extract_path


def load_signal_files(subset_path: str, signal_names: list) -> np.ndarray:
    """
    Charge les fichiers de signaux bruts (Inertial Signals).
    Chaque signal = un fichier .txt avec 128 colonnes (fenêtre temporelle).

    Paramètres
    ----------
    subset_path : str
        Chemin vers 'train' ou 'test'
    signal_names : list
        Liste des noms de signaux à charger

    Retourne
    --------
    np.ndarray de forme (n_samples, 128, n_signals)
    """
    signals = []
    signals_path = os.path.join(subset_path, "Inertial Signals")

    for name in signal_names:
        file_path = os.path.join(signals_path, f"{name}.txt")
        # Chaque ligne = un échantillon de 128 valeurs (fenêtre)
        signal_data = pd.read_csv(file_path, delim_whitespace=True, header=None)
        signals.append(signal_data.values)

    # Empilement : (n_samples, n_timesteps, n_signals)
    return np.stack(signals, axis=-1)


def load_uci_har_raw(data_path: str):
    """
    Charge les signaux bruts des capteurs (accéléromètre + gyroscope).
    Utile pour CNN 1D, LSTM, GRU qui travaillent sur les séries temporelles.

    Retourne : X_train, X_test, y_train, y_test (signaux bruts)
    """
    dataset_path = os.path.join(data_path, "UCI HAR Dataset")

    # Noms des 9 signaux bruts (3 axes × 3 capteurs)
    signal_names = [
        "body_acc_x_train", "body_acc_y_train", "body_acc_z_train",
        "body_gyro_x_train", "body_gyro_y_train", "body_gyro_z_train",
        "total_acc_x_train", "total_acc_y_train", "total_acc_z_train",
    ]
    signal_names_test = [s.replace("_train", "_test") for s in signal_names]

    print("📂 Chargement des signaux bruts...")

    X_train = load_signal_files(
        os.path.join(dataset_path, "train"), signal_names
    )
    X_test = load_signal_files(
        os.path.join(dataset_path, "test"), signal_names_test
    )

    # Labels : fichiers y_train.txt et y_test.txt
    y_train = pd.read_csv(
        os.path.join(dataset_path, "train", "y_train.txt"),
        header=None
    ).values.flatten() - 1  # UCI commence à 1, on ramène à 0

    y_test = pd.read_csv(
        os.path.join(dataset_path, "test", "y_test.txt"),
        header=None
    ).values.flatten() - 1

    print(f"✓ Train : {X_train.shape} | Test : {X_test.shape}")
    print(f"✓ Classes uniques : {np.unique(y_train)}")

    return X_train, X_test, y_train, y_test


def load_uci_har_features(data_path: str):
    """
    Charge les 561 features pré-extraites du dataset UCI HAR.
    Utile pour le MLP qui travaille sur des features fixes.

    Retourne : X_train, X_test, y_train, y_test (features)
    """
    dataset_path = os.path.join(data_path, "UCI HAR Dataset")

    print("📂 Chargement des features pré-extraites (561 features)...")

    X_train = pd.read_csv(
        os.path.join(dataset_path, "train", "X_train.txt"),
        delim_whitespace=True, header=None
    ).values

    X_test = pd.read_csv(
        os.path.join(dataset_path, "test", "X_test.txt"),
        delim_whitespace=True, header=None
    ).values

    y_train = pd.read_csv(
        os.path.join(dataset_path, "train", "y_train.txt"),
        header=None
    ).values.flatten() - 1

    y_test = pd.read_csv(
        os.path.join(dataset_path, "test", "y_test.txt"),
        header=None
    ).values.flatten() - 1

    print(f"✓ X_train : {X_train.shape} | X_test : {X_test.shape}")

    return X_train, X_test, y_train, y_test
