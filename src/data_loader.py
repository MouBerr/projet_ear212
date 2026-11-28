"""
Téléchargement et chargement des données du projet EAR212.

Fonctions :
- download_dvf() : télécharge le fichier DVF pour une année donnée
- load_dvf() : charge le fichier DVF en DataFrame (filtré Île-de-France)
- download_communes_geojson() : télécharge le GeoJSON des communes
- load_communes_geojson() : charge le GeoJSON des communes
"""

import gzip
import logging
from pathlib import Path

import pandas as pd
import requests

from src.config import (
    DVF_URLS,
    DEPARTEMENTS_IDF,
    GEO_API_URL,
    RAW_DIR,
    EXTERNAL_DIR,
    COLONNES_UTILES,
)

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def download_dvf(annee: int = 2024) -> Path:
    """
    Télécharge le fichier DVF compressé (.csv.gz) pour une année donnée.

    Depuis octobre 2026, les données DVF sont fournies en un fichier unique
    par année (plus de fichiers par département).

    Paramètres
    ----------
    annee : int
        Année des données DVF (2023 ou 2024).

    Retourne
    --------
    Path
        Chemin du fichier .csv.gz téléchargé.

    Note
    ----
    - Ne télécharge pas le fichier s'il existe déjà (cache).
    - Vérifie que le fichier téléchargé n'est pas vide.
    """
    if annee not in DVF_URLS:
        raise ValueError(f"Année non supportée : {annee}. Supportées : {list(DVF_URLS.keys())}")

    url = DVF_URLS[annee]

    # Création du dossier de destination
    dest_dir = RAW_DIR / str(annee)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Nom du fichier : extrait de l'URL
    nom_fichier = url.rstrip("/").split("/")[-1]
    chemin = dest_dir / nom_fichier

    if chemin.exists():
        logger.info(
            f"Fichier déjà présent : {chemin.name} "
            f"({chemin.stat().st_size / 1e6:.1f} Mo)"
        )
    else:
        logger.info(f"Téléchargement de {url}...")
        try:
            reponse = requests.get(url, timeout=300, stream=True)
            reponse.raise_for_status()

            # Téléchargement avec barre de progression simple
            taille_total = int(reponse.headers.get("content-length", 0))
            telecharge = 0
            with open(chemin, "wb") as f:
                for chunk in reponse.iter_content(chunk_size=8192):
                    f.write(chunk)
                    telecharge += len(chunk)
                    if taille_total > 0:
                        pourcent = 100 * telecharge / taille_total
                        if telecharge % (taille_total // 20) < 8192:
                            logger.info(f"  Progression : {pourcent:.0f}%")

            logger.info(
                f"Téléchargé : {chemin.name} ({chemin.stat().st_size / 1e6:.1f} Mo)"
            )
        except requests.RequestException as e:
            logger.error(f"Erreur lors du téléchargement de {url} : {e}")
            raise

    # Vérification que le fichier n'est pas vide
    if chemin.stat().st_size == 0:
        logger.warning(f"Fichier vide : {chemin.name}. Suppression.")
        chemin.unlink()
        raise FileNotFoundError(f"Le fichier téléchargé est vide : {chemin.name}")

    return chemin


def load_dvf(annee: int = 2024) -> pd.DataFrame:
    """
    Charge les données DVF pour une année, filtrées sur l'Île-de-France.

    Le fichier national est filtré pour ne conserver que les départements
    d'Île-de-France (75, 77, 78, 91, 92, 93, 94, 95).

    Paramètres
    ----------
    annee : int
        Année des données DVF.

    Retourne
    --------
    pd.DataFrame
        DataFrame contenant les transactions DVF des départements IDF.
        Ne contient que les colonnes utiles définies dans config.py.
    """
    chemin = download_dvf(annee)

    logger.info(f"Chargement du fichier {chemin.name}...")

    try:
        # Lecture directe du fichier .csv.gz (pandas gère la décompression)
        # On ne charge que les colonnes utiles pour économiser la mémoire
        df = pd.read_csv(
            chemin,
            sep=",",
            compression="gzip",
            dtype={"code_commune": str, "code_departement": str},
            usecols=lambda col: col in COLONNES_UTILES,
            low_memory=False,
        )
    except Exception as e:
        logger.error(f"Erreur lors du chargement de {chemin.name} : {e}")
        raise

    logger.info(f"  {len(df)} lignes chargées (France entière).")

    # Filtrage sur les départements d'Île-de-France
    df = df[df["code_departement"].isin(DEPARTEMENTS_IDF)].copy()
    logger.info(f"  {len(df)} lignes après filtrage Île-de-France.")

    return df


def download_communes_geojson() -> Path:
    """
    Télécharge le GeoJSON des communes d'Île-de-France depuis l'API Géo.

    Retourne
    --------
    Path
        Chemin du fichier GeoJSON téléchargé.
    """
    chemin = EXTERNAL_DIR / "communes_idf.geojson"

    if chemin.exists():
        logger.info(f"GeoJSON déjà présent : {chemin.name}")
        return chemin

    logger.info("Téléchargement du GeoJSON des communes d'Île-de-France...")
    try:
        reponse = requests.get(GEO_API_URL, timeout=30)
        reponse.raise_for_status()
        with open(chemin, "wb") as f:
            f.write(reponse.content)
        logger.info(f"GeoJSON téléchargé : {len(reponse.content) / 1e6:.1f} Mo")
    except requests.RequestException as e:
        logger.error(f"Erreur lors du téléchargement du GeoJSON : {e}")
        raise

    return chemin


def load_communes_geojson() -> dict:
    """
    Charge le GeoJSON des communes d'Île-de-France.

    Retourne
    --------
    dict
        Données GeoJSON parsées.
    """
    import json

    chemin = download_communes_geojson()
    with open(chemin, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"GeoJSON chargé : {len(data['features'])} communes/arrondissements.")
    return data