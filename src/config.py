"""
Configuration du projet EAR212.

Centralise tous les chemins, URLs et constantes pour :
- Éviter les chemins codés en dur
- Faciliter la maintenance
- Garantir la portabilité (chemins relatifs)
"""

from pathlib import Path

# =============================================================================
# Chemins du projet (relatifs à la racine du projet)
# =============================================================================

# Racine du projet : on remonte de src/ vers la racine
PROJET_ROOT = Path(__file__).resolve().parent.parent

# Données
DATA_DIR = PROJET_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

# Sorties
OUTPUTS_DIR = PROJET_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

# =============================================================================
# URLs des sources de données
# =============================================================================

# DVF - URLs des fichiers par année (structure mise à jour en oct. 2026)
# Source : https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/
DVF_URLS = {
    2024: "https://static.data.gouv.fr/resources/demandes-de-valeurs-foncieres-geolocalisees/20261020-114532/full-2024.csv.gz",
    2023: "https://static.data.gouv.fr/resources/demandes-de-valeurs-foncieres-geolocalisees/20261020-114336/full-2023.csv.gz",
}

# Départements d'Île-de-France (pour filtrage)
DEPARTEMENTS_IDF = ["75", "77", "78", "91", "92", "93", "94", "95"]

# API Géo - communes d'Île-de-France (code région 11)
GEO_API_URL = (
    "https://geo.api.gouv.fr/communes"
    "?codeRegion=11"
    "&type=arrondissement-municipal,communeactuelle"
    "&format=geojson"
    "&geometry=contour"
)

# =============================================================================
# Constantes métier
# =============================================================================

# Types de logement
TYPE_APPARTEMENT = "Appartement"
TYPE_MAISON = "Maison"
TYPES_LOGEMENT = [TYPE_APPARTEMENT, TYPE_MAISON]

# Seuil minimum de transactions pour considérer une commune comme fiable
SEUIL_MIN_TRANSACTIONS = 5

# Catégories d'accessibilité
CAT_ACCESSIBLE = "Accessible"
CAT_NON_ACCESSIBLE = "Non accessible"
CAT_DONNEES_INSUFFISANTES = "Données insuffisantes"

# =============================================================================
# Colonnes DVF utiles
# =============================================================================

COLONNES_UTILES = [
    "id_mutation",
    "date_mutation",
    "valeur_fonciere",
    "surface_reelle_bati",
    "nombre_pieces_principales",
    "type_local",
    "code_commune",
    "nom_commune",
    "code_departement",
    "surface_terrain",
    "nombre_de_locaux",
]