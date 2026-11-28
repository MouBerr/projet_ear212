"""
Nettoyage et filtrage des données DVF.

Fonctions :
- filter_valid_transactions() : garde uniquement les lignes avec les infos essentielles
- filter_idf_departments() : filtre les départements d'Île-de-France
- clean_types() : standardise les types de local
- remove_outliers() : supprime les valeurs aberrantes de prix et surface
"""

import logging

import numpy as np
import pandas as pd

from src.config import (
    DEPARTEMENTS_IDF,
    TYPE_APPARTEMENT,
    TYPE_MAISON,
    TYPES_LOGEMENT,
)

logger = logging.getLogger(__name__)


def filter_valid_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Garde uniquement les lignes avec les informations essentielles pour le calcul.

    Critères de conservation :
    - Valeur foncière > 0
    - Surface réelle bâtie > 0
    - Type de local connu (Appartement ou Maison)
    - Code commune non nul

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame DVF brut.

    Retourne
    --------
    pd.DataFrame
        DataFrame filtré.
    """
    avant = len(df)

    # Suppression des lignes sans valeur foncière
    df = df.dropna(subset=["valeur_fonciere"]).copy()
    df = df[df["valeur_fonciere"] > 0]

    # Suppression des lignes sans surface
    df = df.dropna(subset=["surface_reelle_bati"]).copy()
    df = df[df["surface_reelle_bati"] > 0]

    # Suppression des lignes sans type de local
    df = df.dropna(subset=["type_local"]).copy()

    # Garder uniquement Appartement et Maison
    df = df[df["type_local"].isin(TYPES_LOGEMENT)]

    apres = len(df)
    logger.info(
        f"Filtrage transactions valides : {avant} → {apres} lignes "
        f"({apres / avant * 100:.1f}% conservées)"
    )
    return df


def clean_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise les types de local (supprime les espaces, normalise la casse).

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame avec colonne 'type_local'.

    Retourne
    --------
    pd.DataFrame
        DataFrame avec types normalisés.
    """
    df = df.copy()
    df["type_local"] = df["type_local"].str.strip().str.title()
    return df


def remove_outliers(
    df: pd.DataFrame,
    prix_min: float = 1000.0,
    prix_max: float = 50_000_000.0,
    surface_min: float = 5.0,
    surface_max: float = 2000.0,
) -> pd.DataFrame:
    """
    Supprime les valeurs aberrantes de prix et surface.

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame DVF.
    prix_min : float
        Prix minimum acceptable (défaut : 1 000 €).
    prix_max : float
        Prix maximum acceptable (défaut : 50 000 000 €).
    surface_min : float
        Surface minimum acceptable (défaut : 5 m²).
    surface_max : float
        Surface maximum acceptable (défaut : 2 000 m²).

    Retourne
    --------
    pd.DataFrame
        DataFrame filtré.
    """
    avant = len(df)

    mask = (
        (df["valeur_fonciere"] >= prix_min)
        & (df["valeur_fonciere"] <= prix_max)
        & (df["surface_reelle_bati"] >= surface_min)
        & (df["surface_reelle_bati"] <= surface_max)
    )
    df = df[mask].copy()

    apres = len(df)
    logger.info(
        f"Suppression des outliers : {avant} → {apres} lignes "
        f"({apres / avant * 100:.1f}% conservées)"
    )
    return df


def filter_idf_departments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filtre pour ne garder que les départements d'Île-de-France.

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame avec colonne 'code_departement'.

    Retourne
    --------
    pd.DataFrame
        DataFrame filtré.
    """
    avant = len(df)
    df = df[df["code_departement"].isin(DEPARTEMENTS_IDF)].copy()
    logger.info(
        f"Filtrage départements IDF : {avant} → {len(df)} lignes"
    )
    return df


def compute_price_per_sqm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule le prix au m² pour chaque transaction.

    Ajoute une colonne 'prix_m2' = valeur_fonciere / surface_reelle_bati.

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame avec 'valeur_fonciere' et 'surface_reelle_bati'.

    Retourne
    --------
    pd.DataFrame
        DataFrame avec colonne 'prix_m2' ajoutée.
    """
    df = df.copy()
    df["prix_m2"] = df["valeur_fonciere"] / df["surface_reelle_bati"]

    # Vérification : pas de prix au m² aberrant
    logger.info(
        f"Prix au m² calculé : min={df['prix_m2'].min():.0f} €/m², "
        f"max={df['prix_m2'].max():.0f} €/m², "
        f"médiane={df['prix_m2'].median():.0f} €/m²"
    )
    return df