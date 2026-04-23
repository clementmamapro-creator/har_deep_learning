# =============================================================
#  src/evaluate.py — Projet 1 : HAR
#  Responsabilité : Évaluer les modèles et générer le tableau
#  comparatif (Accuracy, F1, ROC-AUC, temps, paramètres...)
# =============================================================

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score
)
import tensorflow as tf

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CLASS_NAMES, FIGURES_DIR, METRICS_DIR, N_CLASSES


def evaluate_model(model, model_name: str,
                   X_test: np.ndarray, y_test_int: np.ndarray,
                   y_test_onehot: np.ndarray) -> dict:
    """
    Calcule toutes les métriques pour un modèle.

    Paramètres
    ----------
    model        : modèle Keras entraîné
    model_name   : str
    X_test       : données de test
    y_test_int   : labels entiers (0..5)
    y_test_onehot: labels one-hot

    Retourne
    --------
    dict de métriques
    """
    print(f"\n📊 Évaluation : {model_name}")

    # Prédictions
    y_proba = model.predict(X_test, verbose=0)     # probabilités
    y_pred  = np.argmax(y_proba, axis=1)           # classe prédite

    # --- Calcul des métriques ---
    acc       = accuracy_score(y_test_int, y_pred)
    precision = precision_score(y_test_int, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_test_int, y_pred, average="weighted", zero_division=0)
    f1        = f1_score(y_test_int, y_pred, average="weighted", zero_division=0)

    # ROC-AUC multi-classe : on utilise One-vs-Rest
    try:
        roc_auc = roc_auc_score(y_test_onehot, y_proba,
                                multi_class="ovr", average="weighted")
    except ValueError:
        roc_auc = None  # Peut échouer si certaines classes absentes du test

    # Taille mémoire du modèle sauvegardé (Mo)
    model_path = os.path.join(
        os.path.dirname(__file__), "..", "models", f"{model_name}_best.keras"
    )
    model_size_mb = (
        os.path.getsize(model_path) / (1024 * 1024)
        if os.path.exists(model_path) else None
    )

    metrics = {
        "accuracy"    : round(acc, 4),
        "precision"   : round(precision, 4),
        "recall"      : round(recall, 4),
        "f1_score"    : round(f1, 4),
        "roc_auc"     : round(roc_auc, 4) if roc_auc else "N/A",
        "n_params"    : model.count_params(),
        "model_size_mb": round(model_size_mb, 2) if model_size_mb else "N/A",
    }

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1-score  : {f1:.4f}")
    print(f"  ROC-AUC   : {roc_auc:.4f}" if roc_auc else "  ROC-AUC   : N/A")

    return metrics


def generate_comparison_table(all_metrics: dict, all_train_info: dict) -> pd.DataFrame:
    """
    Génère le tableau comparatif final de tous les modèles.
    Ce tableau est le livrable clé du projet.
    """
    rows = []
    for model_name, metrics in all_metrics.items():
        row = {
            "Modèle"           : model_name,
            "Accuracy"         : f"{metrics['accuracy']:.4f}",
            "Precision"        : f"{metrics['precision']:.4f}",
            "Recall"           : f"{metrics['recall']:.4f}",
            "F1-score"         : f"{metrics['f1_score']:.4f}",
            "ROC-AUC"          : metrics['roc_auc'],
            "Temps (s)"        : all_train_info[model_name]["training_time"],
            "Epochs"           : all_train_info[model_name]["epochs_run"],
            "Paramètres"       : f"{metrics['n_params']:,}",
            "Taille (Mo)"      : metrics['model_size_mb'],
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Sauvegarder en CSV
    csv_path = os.path.join(METRICS_DIR, "comparaison_modeles.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n✓ Tableau sauvegardé : {csv_path}")

    return df


def plot_learning_curves(histories: dict, save: bool = True):
    """
    Trace les courbes loss et accuracy pour chaque modèle.
    Ces courbes permettent de détecter le surapprentissage (overfitting).
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)
    n_models = len(histories)

    fig, axes = plt.subplots(n_models, 2, figsize=(14, 4 * n_models))
    fig.suptitle("Courbes d'apprentissage — Projet 1 HAR", fontsize=14, y=1.01)

    for i, (name, history) in enumerate(histories.items()):
        ax_loss, ax_acc = axes[i, 0], axes[i, 1]

        # Courbe de perte
        ax_loss.plot(history["loss"], label="Train")
        ax_loss.plot(history["val_loss"], label="Validation")
        ax_loss.set_title(f"{name} — Loss")
        ax_loss.set_xlabel("Epochs")
        ax_loss.set_ylabel("Loss")
        ax_loss.legend()
        ax_loss.grid(True, alpha=0.3)

        # Courbe d'accuracy
        ax_acc.plot(history["accuracy"], label="Train")
        ax_acc.plot(history["val_accuracy"], label="Validation")
        ax_acc.set_title(f"{name} — Accuracy")
        ax_acc.set_xlabel("Epochs")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.legend()
        ax_acc.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(FIGURES_DIR, "learning_curves.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"✓ Courbes sauvegardées : {path}")
    plt.show()


def plot_confusion_matrix(model, model_name: str,
                          X_test: np.ndarray, y_test_int: np.ndarray):
    """
    Affiche la matrice de confusion pour un modèle.
    Utile pour voir quelles activités sont confondues entre elles.
    """
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    cm = confusion_matrix(y_test_int, y_pred)

    labels = list(CLASS_NAMES.values())
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title(f"Matrice de Confusion — {model_name}")
    plt.ylabel("Réel")
    plt.xlabel("Prédit")
    plt.tight_layout()

    path = os.path.join(FIGURES_DIR, f"confusion_{model_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"✓ Matrice sauvegardée : {path}")
    plt.show()
