"""
Module de comparaison inter-annuelle des prix immobiliers.

Compare les prix au m² entre 2023 et 2024 pour analyser :
- L evolution des prix par commune
- Les tendances par type de logement
- La stabilite du marche
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, TABLES_DIR
from src.data_cleaning import (
    clean_types,
    compute_price_per_sqm,
    filter_valid_transactions,
    remove_outliers,
)
from src.data_loader import load_dvf
from src.mutation_processing import process_mutations
from src.statistics import compute_median_price_per_commune

logger = logging.getLogger(__name__)


def charger_et_preparer(annee: int) -> pd.DataFrame:
    """
    Charge et prepare les donnees DVF pour une annee donnee.
    """
    logger.info(f"Chargement des donnees {annee}...")
    df = load_dvf(annee)
    df = clean_types(df)
    df = filter_valid_transactions(df)
    df = remove_outliers(df)
    df = process_mutations(df)
    df = compute_price_per_sqm(df)
    logger.info(f"  {len(df)} logements prepares pour {annee}")
    return df


def preparer_comparaison(
    df_2023: pd.DataFrame,
    df_2024: pd.DataFrame,
    type_logement: str | None = None,
) -> pd.DataFrame:
    """
    Prepare un DataFrame de comparaison entre deux annees.
    """
    stats_2023 = compute_median_price_per_commune(df_2023, type_logement)
    stats_2024 = compute_median_price_per_commune(df_2024, type_logement)

    comparaison = pd.merge(
        stats_2023[["code_commune", "nom_commune", "prix_m2_median", "nb_transactions"]]
        .rename(columns={
            "prix_m2_median": "prix_m2_2023",
            "nb_transactions": "nb_transactions_2023",
        }),
        stats_2024[["code_commune", "prix_m2_median", "nb_transactions"]]
        .rename(columns={
            "prix_m2_median": "prix_m2_2024",
            "nb_transactions": "nb_transactions_2024",
        }),
        on="code_commune",
        how="inner",
    )

    comparaison["variation_prix"] = (
        (comparaison["prix_m2_2024"] - comparaison["prix_m2_2023"])
        / comparaison["prix_m2_2023"]
        * 100
    ).round(1)

    comparaison["variation_absolue"] = (
        comparaison["prix_m2_2024"] - comparaison["prix_m2_2023"]
    )

    logger.info(
        f"Comparaison preparee : {len(comparaison)} communes communes "
        f"aux deux annees"
    )

    return comparaison


def afficher_top_variations(comparaison: pd.DataFrame, n: int = 10):
    """Affiche les communes avec les plus fortes hausses et baisses."""
    print(f"\n>>> Top {n} des plus fortes HAUSSES :")
    top_hausses = comparaison.nlargest(n, "variation_prix")
    for _, row in top_hausses.iterrows():
        print(
            f"  {row['nom_commune']:30s} "
            f"{row['prix_m2_2023']:>6} EUR/m2 -> "
            f"{row['prix_m2_2024']:>6} EUR/m2 "
            f"(+{row['variation_prix']:>5.1f}%)"
        )

    print(f"\n>>> Top {n} des plus fortes BAISSES :")
    top_baisses = comparaison.nsmallest(n, "variation_prix")
    for _, row in top_baisses.iterrows():
        print(
            f"  {row['nom_commune']:30s} "
            f"{row['prix_m2_2023']:>6} EUR/m2 -> "
            f"{row['prix_m2_2024']:>6} EUR/m2 "
            f"({row['variation_prix']:>5.1f}%)"
        )


def plot_comparaison_annees(
    comparaison: pd.DataFrame,
    type_logement: str = "Tous types",
    nom_fichier: str = "comparaison_2023_2024.png",
):
    """Genere un graphique de comparaison des prix entre 2023 et 2024."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    # 1. Nuage de points 2023 vs 2024
    ax = axes[0]
    ax.scatter(
        comparaison["prix_m2_2023"],
        comparaison["prix_m2_2024"],
        alpha=0.4, s=20, c="steelblue",
        edgecolors="white", linewidth=0.3,
    )
    max_val = max(
        comparaison["prix_m2_2023"].max(),
        comparaison["prix_m2_2024"].max(),
    )
    ax.plot([0, max_val], [0, max_val], "r--", alpha=0.5, label="Stable")
    ax.set_xlabel("Prix median 2023 (EUR/m2)")
    ax.set_ylabel("Prix median 2024 (EUR/m2)")
    ax.set_title("Correlation des prix 2023 vs 2024")
    ax.legend()
    ax.axis("equal")

    # 2. Histogramme des variations
    ax = axes[1]
    variations = comparaison["variation_prix"].dropna()
    ax.hist(variations, bins=50, color="steelblue", edgecolor="white", alpha=0.7)
    ax.axvline(0, color="red", linestyle="--", alpha=0.5, label="Stable")
    ax.axvline(
        variations.median(),
        color="green", linestyle="--", alpha=0.5,
        label=f"Mediane: {variations.median():.1f}%",
    )
    ax.set_xlabel("Variation des prix (%)")
    ax.set_ylabel("Nombre de communes")
    ax.set_title("Distribution des variations de prix")
    ax.legend()

    # 3. Top 10 hausses et baisses
    ax = axes[2]
    top_hausses = comparaison.nlargest(10, "variation_prix")
    top_baisses = comparaison.nsmallest(10, "variation_prix")
    top_combine = pd.concat([top_hausses, top_baisses])

    couleurs = [
        "#e74c3c" if v < 0 else "#2ecc71"
        for v in top_combine["variation_prix"]
    ]

    ax.barh(
        range(len(top_combine)),
        top_combine["variation_prix"],
        color=couleurs, edgecolor="white",
    )
    ax.set_yticks(range(len(top_combine)))
    ax.set_yticklabels(top_combine["nom_commune"], fontsize=8)
    ax.set_xlabel("Variation (%)")
    ax.set_title("Top 10 hausses et baisses")
    ax.axvline(0, color="black", linestyle="-", linewidth=0.5)

    plt.suptitle(
        f"Evolution des prix {type_logement} - 2023 vs 2024",
        fontweight="bold", fontsize=14,
    )
    plt.tight_layout()
    chemin = FIGURES_DIR / nom_fichier
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    logger.info(f"Graphique sauvegarde : {chemin}")
    plt.close()


def plot_carte_evolution(
    comparaison: pd.DataFrame,
    geojson_data: dict,
    nom_fichier: str = "carte_evolution_2023_2024.png",
):
    """Genere une carte (matplotlib) de l evolution des prix par commune."""
    dict_variation = dict(
        zip(comparaison["code_commune"], comparaison["variation_prix"])
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    for feature in geojson_data["features"]:
        code = feature["properties"].get("code")
        variation = dict_variation.get(code)

        if variation is None:
            couleur = "#f0f0f0"
        elif variation > 10:
            couleur = "#e74c3c"
        elif variation > 5:
            couleur = "#e67e22"
        elif variation > 0:
            couleur = "#f1c40f"
        elif variation > -5:
            couleur = "#3498db"
        else:
            couleur = "#2c3e50"

        coords = feature["geometry"]["coordinates"]
        geom_type = feature["geometry"]["type"]

        if geom_type == "Polygon":
            poly = np.array(coords[0])
            ax.fill(poly[:, 0], poly[:, 1], color=couleur, ec="white", lw=0.3)
        elif geom_type == "MultiPolygon":
            for polygon in coords:
                poly = np.array(polygon[0])
                ax.fill(poly[:, 0], poly[:, 1], color=couleur, ec="white", lw=0.3)

    ax.set_title(
        "Evolution des prix au m2 en Ile-de-France (2023 -> 2024)",
        fontweight="bold",
    )
    ax.axis("off")

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#e74c3c", label="Hausse > 10%"),
        Patch(facecolor="#e67e22", label="Hausse 5-10%"),
        Patch(facecolor="#f1c40f", label="Hausse 0-5%"),
        Patch(facecolor="#3498db", label="Baisse 0-5%"),
        Patch(facecolor="#2c3e50", label="Baisse > 5%"),
        Patch(facecolor="#f0f0f0", label="Non disponible"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="lower left",
        title="Variation des prix",
    )

    plt.tight_layout()
    chemin = FIGURES_DIR / nom_fichier
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    logger.info(f"Graphique sauvegarde : {chemin}")
    plt.close()


def sauvegarder_comparaison(comparaison: pd.DataFrame, suffixe: str = ""):
    """Sauvegarde le DataFrame de comparaison au format CSV."""
    nom_fichier = f"comparaison_2023_2024{suffixe}.csv"
    chemin = TABLES_DIR / nom_fichier
    comparaison.to_csv(chemin, index=False)
    logger.info(f"Comparaison sauvegardee : {chemin}")


def run_etape3b():
    """
    Execute l etape 3B : comparaison 2023 vs 2024.
    """
    print("\n" + "=" * 60)
    print("ETAPE 3B : Comparaison 2023 vs 2024")
    print("=" * 60)

    # 1. Chargement des deux annees
    print("\n[1/4] Chargement et preparation des donnees...")
    print("  2023...")
    df_2023 = charger_et_preparer(2023)
    print("  2024...")
    df_2024 = charger_et_preparer(2024)

    # 2. Comparaison par type
    print("\n[2/4] Calcul des comparaisons...")

    types_a_comparer = [
        (None, "Tous types"),
        ("Appartement", "Appartement"),
        ("Maison", "Maison"),
    ]

    resultats = {}
    for type_logement, label in types_a_comparer:
        print(f"  {label}...")
        comparaison = preparer_comparaison(df_2023, df_2024, type_logement)
        resultats[label] = comparaison

        suffixe = f"_{label.lower().replace(' ', '_')}"
        sauvegarder_comparaison(comparaison, suffixe)

    # 3. Affichage des resultats
    print("\n[3/4] Resultats...")
    for label, comparaison in resultats.items():
        print(f"\n--- {label} ---")
        print(f"  Communes comparees : {len(comparaison)}")
        print(f"  Variation mediane : {comparaison['variation_prix'].median():.1f}%")
        print(f"  Variation moyenne : {comparaison['variation_prix'].mean():.1f}%")
        afficher_top_variations(comparaison, 5)

    # 4. Graphiques
    print("\n[4/4] Generation des graphiques...")
    for type_logement, label in types_a_comparer:
        suffixe = f"_{label.lower().replace(' ', '_')}"
        plot_comparaison_annees(
            resultats[label],
            type_logement=label,
            nom_fichier=f"comparaison_2023_2024{suffixe}.png",
        )

    print("\n" + "=" * 60)
    print("ETAPE 3B terminee avec succes !")
    print("=" * 60)

    return resultats
