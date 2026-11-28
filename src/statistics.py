"""
Calculs statistiques sur les prix immobiliers.

Fonctions :
- compute_median_price_per_commune() : prix median au m2 par commune
- get_top_10_expensive() : top 10 des communes les plus cheres
- generate_summary_table() : tableau recapitulatif
"""

import logging

import pandas as pd

from src.config import SEUIL_MIN_TRANSACTIONS

logger = logging.getLogger(__name__)


def compute_median_price_per_commune(
    df: pd.DataFrame,
    type_logement: str | None = None,
    seuil_min: int = SEUIL_MIN_TRANSACTIONS,
) -> pd.DataFrame:
    if type_logement:
        df_filtre = df[df["type_local"] == type_logement].copy()
        suffixe = f" ({type_logement})"
    else:
        df_filtre = df.copy()
        suffixe = " (tous types)"

    stats_communes = (
        df_filtre.groupby(["code_commune", "nom_commune"])
        .agg(
            prix_m2_median=("prix_m2", "median"),
            prix_m2_mean=("prix_m2", "mean"),
            prix_m2_std=("prix_m2", "std"),
            nb_transactions=("prix_m2", "count"),
            prix_m2_q25=("prix_m2", lambda x: x.quantile(0.25)),
            prix_m2_q75=("prix_m2", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )

    cols_prix = ["prix_m2_median", "prix_m2_mean", "prix_m2_std", "prix_m2_q25", "prix_m2_q75"]
    for col in cols_prix:
        stats_communes[col] = stats_communes[col].round(0)
        stats_communes[col] = stats_communes[col].fillna(0).astype(int)

    avant_seuil = len(stats_communes)
    stats_communes = stats_communes[stats_communes["nb_transactions"] >= seuil_min].copy()
    apres_seuil = len(stats_communes)

    logger.info(
        f"Statistiques par commune{suffixe} : "
        f"{avant_seuil} communes -> {apres_seuil} apres seuil de {seuil_min} transactions"
    )

    if type_logement:
        stats_communes["type_logement"] = type_logement

    return stats_communes.sort_values("prix_m2_median", ascending=False)


def get_top_10_expensive(
    df: pd.DataFrame,
    type_logement: str | None = None,
    seuil_min: int = SEUIL_MIN_TRANSACTIONS,
) -> pd.DataFrame:
    stats = compute_median_price_per_commune(df, type_logement, seuil_min=seuil_min)
    top_10 = stats.head(10).reset_index(drop=True)
    top_10.index = top_10.index + 1

    type_str = type_logement if type_logement else "Tous types"
    logger.info(f"\n=== Top 10 des communes les plus cheres ({type_str}) ===")
    for _, row in top_10.iterrows():
        logger.info(
            f"  {row.name}. {row['nom_commune']} ({row['code_commune']}) : "
            f"{row['prix_m2_median']:>6} EUR/m2 median - "
            f"{row['nb_transactions']} transactions"
        )

    return top_10


def generate_summary_table(
    df_appartements: pd.DataFrame,
    df_maisons: pd.DataFrame,
) -> pd.DataFrame:
    app = df_appartements.rename(
        columns={
            "prix_m2_median": "prix_m2_median_app",
            "prix_m2_mean": "prix_m2_mean_app",
            "nb_transactions": "nb_transactions_app",
        }
    )
    mai = df_maisons.rename(
        columns={
            "prix_m2_median": "prix_m2_median_maison",
            "prix_m2_mean": "prix_m2_mean_maison",
            "nb_transactions": "nb_transactions_maison",
        }
    )

    summary = pd.merge(
        app[["code_commune", "nom_commune", "prix_m2_median_app", "nb_transactions_app"]],
        mai[["code_commune", "prix_m2_median_maison", "nb_transactions_maison"]],
        on="code_commune",
        how="outer",
    )

    summary["ratio_maison_appart"] = (
        summary["prix_m2_median_maison"] / summary["prix_m2_median_app"]
    ).round(2)

    return summary.sort_values("prix_m2_median_app", ascending=False)
