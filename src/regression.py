"""
Module de régression pour la prédiction des prix immobiliers.

Implémente trois modèles :
1. Régression Linéaire (baseline)
2. Random Forest Regressor
3. Gradient Boosting Regressor

Évalue et compare les performances des modèles.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import FIGURES_DIR, TABLES_DIR

logger = logging.getLogger(__name__)

# Modèles disponibles
MODELES = {
    "Régression Linéaire": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
    ),
}


def preparer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prépare les features pour la régression à partir du DataFrame nettoyé.

    Features utilisées :
    - surface_reelle_bati : surface du bien
    - nombre_pieces_principales : nombre de pièces
    - type_local (one-hot) : Appartement / Maison
    - code_departement (one-hot) : département

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame nettoyé et traité (avec prix_m2).

    Retourne
    --------
    tuple[pd.DataFrame, pd.Series]
        X : features (DataFrame)
        y : target (prix_m2)
    """
    df_model = df[df["prix_m2"] > 0].copy()

    # Features numériques
    features = ["surface_reelle_bati", "nombre_pieces_principales"]

    # One-hot encoding du type de local
    df_model["type_local"] = df_model["type_local"].fillna("Inconnu")
    type_dummies = pd.get_dummies(df_model["type_local"], prefix="type", drop_first=False)

    # One-hot encoding du département
    df_model["code_departement"] = df_model["code_departement"].fillna("00")
    dep_dummies = pd.get_dummies(df_model["code_departement"], prefix="dep", drop_first=False)

    # Assemblage
    X = pd.concat(
        [df_model[features], type_dummies, dep_dummies],
        axis=1,
    )
    y = df_model["prix_m2"]

    logger.info(
        f"Features préparées : {X.shape[0]} lignes, "
        f"{X.shape[1]} colonnes ({len(features)} numériques + "
        f"{type_dummies.shape[1]} types + {dep_dummies.shape[1]} départements)"
    )

    return X, y


def entrainer_modeles(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
) -> dict:
    """
    Entraîne et évalue tous les modèles de régression.

    Paramètres
    ----------
    X : pd.DataFrame
        Features.
    y : pd.Series
        Target (prix_m2).
    test_size : float
        Proportion des données de test (défaut: 0.2).

    Retourne
    --------
    dict
        Dictionnaire contenant les résultats par modèle :
        - "modeles" : les modèles entraînés
        - "resultats" : DataFrame des métriques
        - "predictions" : DataFrame des prédictions vs réelles
    """
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # Standardisation (utile pour la régression linéaire)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    resultats = []
    predictions = {}
    modeles_entrained = {}

    for nom, modele in MODELES.items():
        logger.info(f"Entraînement du modèle : {nom}...")

        # Choix des données (standardisées ou non selon le modèle)
        if isinstance(modele, LinearRegression):
            modele.fit(X_train_scaled, y_train)
            y_pred = modele.predict(X_test_scaled)
        else:
            modele.fit(X_train, y_train)
            y_pred = modele.predict(X_test)

        modeles_entrained[nom] = modele
        predictions[nom] = pd.DataFrame({
            "y_reel": y_test.values,
            "y_pred": y_pred,
        })

        # Métriques
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        resultats.append({
            "Modèle": nom,
            "R²": round(r2, 4),
            "MAE (€/m²)": round(mae, 1),
            "RMSE (€/m²)": round(rmse, 1),
            "MAE %": round(mae / y_test.mean() * 100, 1),
        })

        logger.info(
            f"  {nom} : R²={r2:.4f}, "
            f"MAE={mae:.1f} €/m², "
            f"RMSE={rmse:.1f} €/m²"
        )

    df_resultats = pd.DataFrame(resultats).set_index("Modèle")

    return {
        "modeles": modeles_entrained,
        "resultats": df_resultats,
        "predictions": predictions,
        "scaler": scaler,
    }


def afficher_comparaison(resultats: dict):
    """Affiche un tableau comparatif des modèles."""
    print("\n" + "=" * 60)
    print("COMPARAISON DES MODÈLES DE RÉGRESSION")
    print("=" * 60)
    print(resultats["resultats"].to_string())
    print("=" * 60)


def plot_comparaison_modeles(
    resultats: dict,
    nom_fichier: str = "comparaison_modeles.png",
):
    """
    Génère un graphique comparant les performances des modèles.

    Paramètres
    ----------
    resultats : dict
        Résultats de entrainer_modeles().
    nom_fichier : str
        Nom du fichier de sortie.
    """
    df_res = resultats["resultats"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # R²
    axes[0].barh(
        df_res.index,
        df_res["R²"],
        color=sns.color_palette("viridis", len(df_res)),
    )
    axes[0].set_xlabel("R²")
    axes[0].set_title("Coefficient de détermination R²")
    axes[0].set_xlim(0, 1)
    for i, v in enumerate(df_res["R²"]):
        axes[0].text(v + 0.01, i, f"{v:.4f}", va="center")

    # MAE
    axes[1].barh(
        df_res.index,
        df_res["MAE (€/m²)"],
        color=sns.color_palette("magma", len(df_res)),
    )
    axes[1].set_xlabel("MAE (€/m²)")
    axes[1].set_title("Erreur Absolue Moyenne")
    for i, v in enumerate(df_res["MAE (€/m²)"]):
        axes[1].text(v + 5, i, f"{v:.0f}", va="center")

    # RMSE
    axes[2].barh(
        df_res.index,
        df_res["RMSE (€/m²)"],
        color=sns.color_palette("rocket", len(df_res)),
    )
    axes[2].set_xlabel("RMSE (€/m²)")
    axes[2].set_title("Racine de l'Erreur Quadratique Moyenne")
    for i, v in enumerate(df_res["RMSE (€/m²)"]):
        axes[2].text(v + 5, i, f"{v:.0f}", va="center")

    plt.suptitle("Comparaison des Modèles de Régression", fontweight="bold")
    plt.tight_layout()
    chemin = FIGURES_DIR / nom_fichier
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    logger.info(f"Graphique sauvegardé : {chemin}")
    plt.close()


def plot_predictions_vs_reelles(
    resultats: dict,
    nom_fichier: str = "predictions_vs_reelles.png",
):
    """
    Génère un nuage de points prédictions vs valeurs réelles pour chaque modèle.

    Paramètres
    ----------
    resultats : dict
        Résultats de entrainer_modeles().
    nom_fichier : str
        Nom du fichier de sortie.
    """
    predictions = resultats["predictions"]
    n_modeles = len(predictions)
    fig, axes = plt.subplots(1, n_modeles, figsize=(6 * n_modeles, 6))

    if n_modeles == 1:
        axes = [axes]

    for ax, (nom, pred) in zip(axes, predictions.items()):
        ax.scatter(
            pred["y_reel"],
            pred["y_pred"],
            alpha=0.3,
            s=5,
            c="steelblue",
        )

        # Ligne de prédiction parfaite
        max_val = max(pred["y_reel"].max(), pred["y_pred"].max())
        ax.plot([0, max_val], [0, max_val], "r--", alpha=0.5, label="Parfait")

        ax.set_xlabel("Prix réel (€/m²)")
        ax.set_ylabel("Prix prédit (€/m²)")
        ax.set_title(f"{nom}")
        ax.legend()
        ax.axis("equal")

    plt.suptitle("Prédictions vs Valeurs Réelles", fontweight="bold")
    plt.tight_layout()
    chemin = FIGURES_DIR / nom_fichier
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    logger.info(f"Graphique sauvegardé : {chemin}")
    plt.close()


def plot_importance_features(
    resultats: dict,
    X: pd.DataFrame,
    nom_fichier: str = "importance_features.png",
):
    """
    Génère un graphique de l'importance des features pour Random Forest
    et Gradient Boosting.

    Paramètres
    ----------
    resultats : dict
        Résultats de entrainer_modeles().
    X : pd.DataFrame
        Features (pour les noms des colonnes).
    nom_fichier : str
        Nom du fichier de sortie.
    """
    modeles = resultats["modeles"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (nom, modele) in zip(axes, modeles.items()):
        if not hasattr(modele, "feature_importances_"):
            ax.text(
                0.5, 0.5,
                f"{nom}\n(pas d'importance\ndisponible)",
                ha="center", va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(nom)
            continue

        importances = pd.DataFrame({
            "feature": X.columns,
            "importance": modele.feature_importances_,
        }).sort_values("importance", ascending=True)

        # Top 15 features
        top_n = min(15, len(importances))
        importances_top = importances.tail(top_n)

        ax.barh(
            range(len(importances_top)),
            importances_top["importance"],
            color="steelblue",
        )
        ax.set_yticks(range(len(importances_top)))
        ax.set_yticklabels(importances_top["feature"], fontsize=8)
        ax.set_xlabel("Importance")
        ax.set_title(f"Importance des features - {nom}")

    plt.tight_layout()
    chemin = FIGURES_DIR / nom_fichier
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    logger.info(f"Graphique sauvegardé : {chemin}")
    plt.close()


def sauvegarder_resultats(resultats: dict):
    """Sauvegarde les résultats au format CSV."""
    resultats["resultats"].to_csv(
        TABLES_DIR / "comparaison_modeles.csv",
    )
    logger.info(f"Résultats sauvegardés dans {TABLES_DIR / 'comparaison_modeles.csv'}")


def run_etape3(df: pd.DataFrame):
    """
    Exécute l'étape 3A : modèles de régression.

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame traité (sortie de process_mutations).
    """
    print("\n" + "=" * 60)
    print("ÉTAPE 3A : Modèles de Régression")
    print("=" * 60)

    # 1. Préparation des features
    print("\n[1/4] Préparation des features...")
    X, y = preparer_features(df)
    print(f"  {len(X)} échantillons, {X.shape[1]} features")

    # 2. Entraînement des modèles
    print("\n[2/4] Entraînement des modèles...")
    resultats = entrainer_modeles(X, y)

    # 3. Affichage des résultats
    print("\n[3/4] Résultats...")
    afficher_comparaison(resultats)

    # 4. Graphiques
    print("\n[4/4] Génération des graphiques...")
    plot_comparaison_modeles(resultats)
    plot_predictions_vs_reelles(resultats)
    plot_importance_features(resultats, X)
    sauvegarder_resultats(resultats)

    print("\n" + "=" * 60)
    print("ÉTAPE 3A terminée avec succès !")
    print("=" * 60)

    return resultats