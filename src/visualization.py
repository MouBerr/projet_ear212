"""
Visualisation des resultats du projet EAR212.

Fonctions :
- plot_top_10_bar() : graphique en barres du top 10
- plot_price_distribution() : distribution des prix au m2
- plot_comparison_app_maison() : comparaison appartements vs maisons
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR

logger = logging.getLogger(__name__)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def plot_top_10_bar(
    top_10: pd.DataFrame,
    titre: str = "Top 10 des communes les plus cheres",
    nom_fichier: str = "top_10_appartements.png",
):
    fig, ax = plt.subplots(figsize=(12, 6))
    data = top_10.sort_values("prix_m2_median", ascending=True)

    bars = ax.barh(
        data["nom_commune"],
        data["prix_m2_median"],
        color=sns.color_palette("RdYlGn_r", len(data)),
        edgecolor="white",
        linewidth=0.5,
    )

    for bar, prix, nb in zip(bars, data["prix_m2_median"], data["nb_transactions"]):
        ax.text(
            bar.get_width() + 100,
            bar.get_y() + bar.get_height() / 2,
            f"{prix:>5} EUR/m2  (n={nb})",
            va="center",
            fontsize=9,
        )

    ax.set_xlabel("Prix median au m2 (EUR)")
    ax.set_ylabel("Commune")
    ax.set_title(titre, fontsize=14, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    sm = plt.cm.ScalarMappable(
        cmap="RdYlGn_r",
        norm=plt.Normalize(
            vmin=data["prix_m2_median"].min(),
            vmax=data["prix_m2_median"].max(),
        ),
    )
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.6)
    cbar.set_label("Prix au m2 (EUR)")

    plt.tight_layout()
    chemin = FIGURES_DIR / nom_fichier
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    logger.info(f"Graphique sauvegarde : {chemin}")
    plt.close()


def plot_price_distribution(
    df: pd.DataFrame,
    type_logement: str = "Appartement",
    nom_fichier: str = "distribution_prix_appartements.png",
):
    df_filtre = df[df["type_local"] == type_logement].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(
        df_filtre["prix_m2"],
        bins=80,
        color="steelblue",
        edgecolor="white",
        alpha=0.7,
    )
    axes[0].axvline(
        df_filtre["prix_m2"].median(),
        color="red",
        linestyle="--",
        label=f"Mediane: {df_filtre['prix_m2'].median():.0f} EUR/m2",
    )
    axes[0].set_xlabel("Prix au m2 (EUR)")
    axes[0].set_ylabel("Nombre de transactions")
    axes[0].set_title(f"Distribution des prix ({type_logement})")
    axes[0].legend()
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    axes[1].boxplot(
        df_filtre["prix_m2"],
        vert=True,
        patch_artist=True,
        boxprops=dict(facecolor="lightblue"),
    )
    axes[1].set_ylabel("Prix au m2 (EUR)")
    axes[1].set_title(f"Boxplot des prix ({type_logement})")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    plt.tight_layout()
    chemin = FIGURES_DIR / nom_fichier
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    logger.info(f"Graphique sauvegarde : {chemin}")
    plt.close()


def plot_comparison_app_maison(
    df: pd.DataFrame,
    nom_fichier: str = "comparaison_appart_maison.png",
):
    fig, ax = plt.subplots(figsize=(10, 6))

    types = ["Appartement", "Maison"]
    data = [df[df["type_local"] == t]["prix_m2"].values for t in types]

    bp = ax.boxplot(
        data,
        tick_labels=types,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="red", markersize=8),
    )

    colors = ["lightblue", "lightgreen"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    for i, t in enumerate(types):
        nb = len(df[df["type_local"] == t])
        ax.text(
            i + 1,
            ax.get_ylim()[1] * 0.95,
            f"n={nb}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylabel("Prix au m2 (EUR)")
    ax.set_title("Comparaison des prix au m2 : Appartements vs Maisons")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    plt.tight_layout()
    chemin = FIGURES_DIR / nom_fichier
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    logger.info(f"Graphique sauvegarde : {chemin}")
    plt.close()


def plot_carte_prix_communes(
    stats_communes: pd.DataFrame,
    nom_fichier: str = "carte_prix_communes.png",
):
    top20 = stats_communes.head(20).sort_values("prix_m2_median", ascending=True)

    fig, ax = plt.subplots(figsize=(14, 8))

    bars = ax.barh(
        top20["nom_commune"],
        top20["prix_m2_median"],
        color=sns.color_palette("viridis", len(top20)),
        edgecolor="white",
        linewidth=0.5,
    )

    for bar, prix, nb in zip(
        bars, top20["prix_m2_median"], top20["nb_transactions"]
    ):
        ax.text(
            bar.get_width() + 50,
            bar.get_y() + bar.get_height() / 2,
            f"{prix:>5} EUR/m2  (n={nb})",
            va="center",
            fontsize=8,
        )

    ax.set_xlabel("Prix median au m2 (EUR)")
    ax.set_title("Top 20 des communes - Prix median au m2")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    plt.tight_layout()
    chemin = FIGURES_DIR / nom_fichier
    plt.savefig(chemin, dpi=150, bbox_inches="tight")
    logger.info(f"Graphique sauvegarde : {chemin}")
    plt.close()
