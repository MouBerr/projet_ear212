"""
Application Streamlit pour le projet EAR212.

Permet à l'utilisateur de :
1. Visualiser les prix au m² par commune sur une carte interactive
2. Filtrer par budget, surface et type de logement
3. Voir les communes accessibles en un coup d'œil
"""

import logging
import sys
from pathlib import Path

# Ajout de la racine du projet au PATH pour les imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import folium
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    CAT_ACCESSIBLE,
    CAT_NON_ACCESSIBLE,
    CAT_DONNEES_INSUFFISANTES,
    DEPARTEMENTS_IDF,
    SEUIL_MIN_TRANSACTIONS,
    TYPE_APPARTEMENT,
    TYPE_MAISON,
)
from src.data_loader import load_dvf, download_communes_geojson, load_communes_geojson
from src.data_cleaning import (
    filter_valid_transactions,
    clean_types,
    remove_outliers,
    compute_price_per_sqm,
)
from src.mutation_processing import process_mutations
from src.statistics import compute_median_price_per_commune
from src.recommendation import is_commune_accessible

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration de la page
# =============================================================================

st.set_page_config(
    page_title="Où acheter avec mon budget en Île-de-France ?",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Cache pour le chargement des données
# =============================================================================

@st.cache_data(show_spinner="Chargement des données DVF 2024...")
def charger_donnees():
    """Charge et prépare les données DVF avec mise en cache Streamlit."""
    df = load_dvf(2024)
    df = clean_types(df)
    df = filter_valid_transactions(df)
    df = remove_outliers(df)
    df = process_mutations(df)
    df = compute_price_per_sqm(df)
    return df


@st.cache_data(show_spinner="Calcul des statistiques par commune...")
def charger_statistiques(df, type_logement=None):
    """Calcule les statistiques par commune avec mise en cache."""
    return compute_median_price_per_commune(df, type_logement)


@st.cache_data(show_spinner="Chargement du fond de carte...")
def charger_geojson():
    """Charge le GeoJSON des communes d'Île-de-France."""
    return load_communes_geojson()


# =============================================================================
# Fonctions de création de la carte
# =============================================================================

def preparer_donnees_carte(
    stats: pd.DataFrame,
    budget: float,
    surface: float,
) -> pd.DataFrame:
    """
    Prépare les données pour la carte en calculant l'accessibilité
    de chaque commune.
    """
    df_carte = stats.copy()
    df_carte["accessible"] = df_carte["prix_m2_median"].apply(
        lambda x: is_commune_accessible(budget, surface, x)
    )
    df_carte["categorie"] = df_carte["accessible"].map(
        {
            True: CAT_ACCESSIBLE,
            False: CAT_NON_ACCESSIBLE,
        }
    )
    df_carte.loc[df_carte["accessible"].isna(), "categorie"] = CAT_DONNEES_INSUFFISANTES
    return df_carte


def get_couleur_categorie(categorie: str) -> str:
    """Retourne la couleur hexadécimale pour une catégorie d'accessibilité."""
    couleurs = {
        CAT_ACCESSIBLE: "#2ecc71",  # Vert
        CAT_NON_ACCESSIBLE: "#e74c3c",  # Rouge
        CAT_DONNEES_INSUFFISANTES: "#95a5a6",  # Gris
    }
    return couleurs.get(categorie, "#95a5a6")


def creer_carte(
    geojson_data: dict,
    df_carte: pd.DataFrame,
    budget: float,
    surface: float,
    type_logement: str,
) -> folium.Map:
    """
    Crée une carte Folium avec les communes colorées selon l'accessibilité.
    """
    # Centre de l'Île-de-France
    carte = folium.Map(
        location=[48.8566, 2.3522],
        zoom_start=9,
            tiles="OpenStreetMap",
        control_scale=True,
    )

    # Création d'un dictionnaire pour un accès rapide aux données
    dict_communes = {}
    for _, row in df_carte.iterrows():
        dict_communes[row["code_commune"]] = row

    # Style de la carte choroplèthe
    def style_function(feature):
        code = feature["properties"]["code"]
        if code in dict_communes:
            row = dict_communes[code]
            couleur = get_couleur_categorie(row["categorie"])
            return {
                "fillColor": couleur,
                "color": "#333333",
                "weight": 1,
                "fillOpacity": 0.7,
            }
        return {
            "fillColor": "#f0f0f0",
            "color": "#cccccc",
            "weight": 0.5,
            "fillOpacity": 0.3,
        }

    # Ajout des polygones
    folium.GeoJson(
        geojson_data,
        name="Communes",
        style_function=style_function,
        highlight_function=lambda x: {"weight": 3, "color": "#333333"},
        tooltip=folium.GeoJsonTooltip(
            fields=["code", "nom"],
            aliases=["Code INSEE", "Commune"],
            localize=True,
        ),
        popup=folium.GeoJsonPopup(
            fields=["code", "nom"],
            aliases=["Code INSEE", "Commune"],
            localize=True,
        ),
    ).add_to(carte)

    # Ajout des marqueurs pour les communes avec données
    for _, row in df_carte.iterrows():
        # On récupère les coordonnées depuis le GeoJSON
        coords = trouver_coordonnees_commune(geojson_data, row["code_commune"])
        if coords is None:
            continue

        couleur = get_couleur_categorie(row["categorie"])
        icone = "check" if row["accessible"] is True else "remove" if row["accessible"] is False else "question"

        # Couleur du marqueur selon l'accessibilité
        couleur_marqueur = "green" if row["accessible"] is True else "red" if row["accessible"] is False else "gray"

        popup_html = f"""
        <div style="font-family: sans-serif; min-width: 200px;">
            <h4>{row['nom_commune']} ({row['code_commune']})</h4>
            <hr>
            <p><b>Prix médian :</b> {row['prix_m2_median']:>6} €/m²</p>
            <p><b>Transactions :</b> {row['nb_transactions']}</p>
            <p><b>Accessible :</b> {row['categorie']}</p>
            <hr>
            <p><b>Budget :</b> {budget:,.0f} €</p>
            <p><b>Surface :</b> {surface:.0f} m²</p>
            <p><b>Type :</b> {type_logement}</p>
        </div>
        """

        folium.Marker(
            location=coords,
            icon=folium.Icon(color=couleur_marqueur, icon=icone, prefix="fa"),
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=row["nom_commune"],
        ).add_to(carte)

    # Ajout de la légende
    legend_html = """
    <div style="position: fixed; bottom: 20px; left: 20px; z-index: 9999;
                background: white; padding: 10px; border-radius: 5px;
                box-shadow: 0 0 10px rgba(0,0,0,0.3); font-size: 14px;">
        <p><b>Légende</b></p>
        <p><span style="color:#2ecc71;">●</span> Accessible</p>
        <p><span style="color:#e74c3c;">●</span> Non accessible</p>
        <p><span style="color:#95a5a6;">●</span> Données insuffisantes</p>
    </div>
    """
    carte.get_root().html.add_child(folium.Element(legend_html))

    return carte


def trouver_coordonnees_commune(geojson_data: dict, code_commune: str) -> tuple | None:
    """
    Trouve les coordonnées (lat, lon) du centroïde d'une commune
    dans le GeoJSON.
    """
    for feature in geojson_data["features"]:
        if feature["properties"].get("code") == code_commune:
            # On prend le centroïde du polygone
            if feature["geometry"]["type"] == "Polygon":
                coords = feature["geometry"]["coordinates"][0]
            elif feature["geometry"]["type"] == "MultiPolygon":
                coords = feature["geometry"]["coordinates"][0][0]
            else:
                continue

            # Calcul du centroïde approximatif
            coords_array = np.array(coords)
            lon, lat = coords_array.mean(axis=0)
            return (lat, lon)

    return None


# =============================================================================
# Interface Streamlit
# =============================================================================

def afficher_introduction():
    """Affiche l'introduction et les explications."""
    st.title("🏠 Où acheter avec mon budget en Île-de-France ?")
    st.markdown(
        """
        Cette application vous aide à trouver les communes d'Île-de-France
        où vous pouvez acheter un bien immobilier selon votre budget et
        vos critères.

        **Comment ça marche ?**
        1. Utilisez les filtres dans la barre latérale
        2. La carte se met à jour automatiquement
        3. Les communes en **vert** sont accessibles, en **rouge** non
        """
    )


def afficher_barre_laterale() -> tuple:
    """
    Affiche les contrôles dans la barre latérale et retourne
    les valeurs sélectionnées.
    """
    st.sidebar.header("🔍 Mes critères")

    budget = st.sidebar.slider(
        "Budget total (€)",
        min_value=50_000,
        max_value=2_000_000,
        value=300_000,
        step=10_000,
        format="%d €",
    )

    surface = st.sidebar.slider(
        "Surface souhaitée (m²)",
        min_value=15,
        max_value=300,
        value=60,
        step=5,
    )

    type_logement = st.sidebar.radio(
        "Type de logement",
        [TYPE_APPARTEMENT, TYPE_MAISON, "Tous types"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**À propos**")
    st.sidebar.info(
        "Données : DVF 2024 (Demandes de Valeurs Foncières)\n\n"
        "Projet EAR212 - CNAM"
    )

    return budget, surface, type_logement


def afficher_tableau_accessible(df_carte: pd.DataFrame):
    """Affiche le tableau des communes accessibles."""
    st.subheader("📋 Communes accessibles")

    df_accessible = df_carte[df_carte["categorie"] == CAT_ACCESSIBLE].copy()

    if len(df_accessible) == 0:
        st.warning(
            "Aucune commune accessible avec ces critères. "
            "Essayez d'augmenter votre budget ou de réduire la surface."
        )
        return

    # Formatage pour l'affichage
    df_display = df_accessible[
        ["nom_commune", "prix_m2_median", "nb_transactions", "prix_m2_q25", "prix_m2_q75"]
    ].copy()
    df_display.columns = [
        "Commune",
        "Prix médian (€/m²)",
        "Transactions",
        "Q25 (€/m²)",
        "Q75 (€/m²)",
    ]
    df_display = df_display.sort_values("Prix médian (€/m²)")

    st.dataframe(
        df_display,
        use_container_width=True,
        column_config={
            "Prix médian (€/m²)": st.column_config.NumberColumn(format="%d €/m²"),
            "Q25 (€/m²)": st.column_config.NumberColumn(format="%d €/m²"),
            "Q75 (€/m²)": st.column_config.NumberColumn(format="%d €/m²"),
        },
    )

    st.caption(
        f"{len(df_accessible)} communes accessibles sur "
        f"{len(df_carte)} communes analysées."
    )


def afficher_statistiques_globales(df_carte: pd.DataFrame):
    """Affiche des statistiques globales sur les communes."""
    st.subheader("📊 Statistiques globales")

    col1, col2, col3, col4 = st.columns(4)

    nb_accessible = len(df_carte[df_carte["categorie"] == CAT_ACCESSIBLE])
    nb_non_accessible = len(df_carte[df_carte["categorie"] == CAT_NON_ACCESSIBLE])
    nb_insuffisant = len(df_carte[df_carte["categorie"] == CAT_DONNEES_INSUFFISANTES])

    with col1:
        st.metric("Communes accessibles", nb_accessible)
    with col2:
        st.metric("Non accessibles", nb_non_accessible)
    with col3:
        st.metric("Données insuffisantes", nb_insuffisant)
    with col4:
        prix_moyen = int(df_carte["prix_m2_median"].mean())
        st.metric("Prix médian moyen", f"{prix_moyen} €/m²")


# =============================================================================
# Point d'entrée principal
# =============================================================================

def main():
    afficher_introduction()

    # Barre latérale
    budget, surface, type_logement = afficher_barre_laterale()

    # Chargement des données
    with st.spinner("Chargement des données DVF 2024..."):
        df = charger_donnees()

    # Statistiques par type de logement
    type_pour_stats = None if type_logement == "Tous types" else type_logement
    stats = charger_statistiques(df, type_pour_stats)

    # Chargement du GeoJSON
    with st.spinner("Chargement du fond de carte..."):
        geojson_data = charger_geojson()

    # Préparation des données pour la carte
    df_carte = preparer_donnees_carte(stats, budget, surface)

    # Création de la carte
    st.subheader("🗺️ Carte interactive des communes")
    st.caption(
        "Zoomez et cliquez sur les marqueurs pour voir les détails de chaque commune."
    )

    carte = creer_carte(geojson_data, df_carte, budget, surface, type_logement)

    # Affichage de la carte
    carte_html = carte._repr_html_()
    st.components.v1.html(carte_html, height=600)

    # Tableau des communes accessibles
    afficher_tableau_accessible(df_carte)

    # Statistiques globales
    afficher_statistiques_globales(df_carte)

    # Pied de page
    st.markdown("---")
    st.caption(
        "Projet EAR212 - Python & IA - CNAM\n\n"
        "Sources : DVF 2024 (data.gouv.fr), "
        "Contours communes (geo.api.gouv.fr)"
    )


if __name__ == "__main__":
    main()