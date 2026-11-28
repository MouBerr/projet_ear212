"""
Traitement des mutations immobilières DVF.

Ce module est le cœur du projet. Il gère la complexité des mutations
qui peuvent comporter plusieurs lignes (plusieurs logements vendus
dans une même transaction).

Rappel : une mutation = un id_mutation.
- Mutation simple : 1 ligne = 1 logement.
- Mutation complexe : plusieurs lignes pour un même id_mutation
  (ex: maison + garage, ou plusieurs appartements).

Méthode retenue :
1. On identifie les mutations simples (1 seul logement principal).
2. Pour les mutations complexes, on applique une règle conservative :
   - Si un seul logement principal (Appartement/Maison) + dépendances,
     on attribue la valeur foncière totale à ce logement principal.
   - Si plusieurs logements principaux, on exclut la mutation
     (impossible de répartir la valeur sans information complémentaire).
"""

import logging

import pandas as pd

from src.config import TYPE_APPARTEMENT, TYPE_MAISON

logger = logging.getLogger(__name__)


def analyze_mutation_structure(df: pd.DataFrame) -> dict:
    """
    Analyse la structure des mutations (simples vs complexes).

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame DVF avec colonne 'id_mutation' et 'type_local'.

    Retourne
    --------
    dict
        Statistiques sur la structure des mutations.
    """
    # Compter le nombre de lignes par mutation
    lignes_par_mutation = df.groupby("id_mutation").size()

    # Compter le nombre de logements principaux (Appartement/Maison) par mutation
    logements_principaux = ["Appartement", "Maison"]
    nb_principaux = (
        df[df["type_local"].isin(logements_principaux)]
        .groupby("id_mutation")
        .size()
    )

    stats = {
        "total_mutations": len(lignes_par_mutation),
        "mutations_1_ligne": (lignes_par_mutation == 1).sum(),
        "mutations_plusieurs_lignes": (lignes_par_mutation > 1).sum(),
        "mutations_1_logement_principal": (nb_principaux == 1).sum(),
        "mutations_plusieurs_logements": (nb_principaux > 1).sum(),
    }

    logger.info("=== Analyse de la structure des mutations ===")
    logger.info(f"Total mutations : {stats['total_mutations']}")
    logger.info(f"  - 1 ligne : {stats['mutations_1_ligne']}")
    logger.info(f"  - Plusieurs lignes : {stats['mutations_plusieurs_lignes']}")
    logger.info(f"  - 1 logement principal : {stats['mutations_1_logement_principal']}")
    logger.info(f"  - Plusieurs logements principaux : {stats['mutations_plusieurs_logements']}")

    return stats


def process_mutations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Traite les mutations pour obtenir une ligne = un logement avec son prix.

    Méthode :
    1. On garde uniquement les lignes de type Appartement ou Maison
       (on ignore les dépendances seules).
    2. Pour chaque mutation, on vérifie le nombre de logements principaux.
    3. Mutation avec 1 seul logement principal :
       - On lui attribue la valeur foncière totale de la mutation.
    4. Mutation avec plusieurs logements principaux :
       - On exclut la mutation (données insuffisantes pour répartir le prix).

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame DVF nettoyé (avec 'id_mutation', 'type_local',
        'valeur_fonciere', 'surface_reelle_bati').

    Retourne
    --------
    pd.DataFrame
        DataFrame avec une ligne par logement, contenant :
        - id_mutation
        - code_commune, nom_commune, code_departement
        - type_local
        - valeur_fonciere (attribuée)
        - surface_reelle_bati
        - prix_m2 (calculé)
        - mutation_complexe : booléen indiquant si la mutation avait
          plusieurs lignes
    """
    avant = len(df)

    # Étape 1 : Garder uniquement les logements principaux
    df_principaux = df[df["type_local"].isin([TYPE_APPARTEMENT, TYPE_MAISON])].copy()

    logger.info(
        f"Logements principaux conservés : {len(df_principaux)} "
        f"(sur {avant} lignes totales)"
    )

    # Étape 2 : Compter le nombre de logements principaux par mutation
    nb_principaux_par_mutation = (
        df_principaux.groupby("id_mutation").size().rename("nb_logements_principaux")
    )

    # Étape 3 : Joindre le compte et classer les mutations
    df_principaux = df_principaux.join(nb_principaux_par_mutation, on="id_mutation")

    # Mutation simple : 1 seul logement principal
    mask_simple = df_principaux["nb_logements_principaux"] == 1
    df_simple = df_principaux[mask_simple].copy()
    df_simple["mutation_complexe"] = False

    # Mutation complexe : plusieurs logements principaux
    mask_complexe = df_principaux["nb_logements_principaux"] > 1
    df_complexe = df_principaux[mask_complexe].copy()
    df_complexe["mutation_complexe"] = True

    logger.info(
        f"Mutations avec 1 logement principal : {len(df_simple)} lignes"
    )
    logger.info(
        f"Mutations avec plusieurs logements principaux (exclues) : "
        f"{len(df_complexe)} lignes"
    )

    # On ne garde que les mutations simples (1 logement principal)
    # Les mutations complexes sont exclues car on ne peut pas répartir
    # le prix de manière fiable entre les logements
    df_resultat = df_simple.copy()

    # Calcul du prix au m²
    df_resultat["prix_m2"] = (
        df_resultat["valeur_fonciere"] / df_resultat["surface_reelle_bati"]
    )

    logger.info(
        f"Résultat final : {len(df_resultat)} logements avec prix au m² calculé"
    )

    return df_resultat


def get_mutation_summary(df_original: pd.DataFrame, df_processed: pd.DataFrame) -> dict:
    """
    Produit un résumé des décisions de traitement des mutations.

    Paramètres
    ----------
    df_original : pd.DataFrame
        DataFrame avant traitement.
    df_processed : pd.DataFrame
        DataFrame après traitement.

    Retourne
    --------
    dict
        Résumé des décisions.
    """
    # Analyse de la structure originale
    stats = analyze_mutation_structure(df_original)

    # Mutations exclues
    ids_original = set(df_original["id_mutation"].unique())
    ids_conserves = set(df_processed["id_mutation"].unique())
    ids_exclus = ids_original - ids_conserves

    resume = {
        **stats,
        "mutations_conservees": len(ids_conserves),
        "mutations_exclues": len(ids_exclus),
        "taux_conservation": (
            len(ids_conserves) / len(ids_original) * 100
            if ids_original
            else 0
        ),
    }

    logger.info("=== Résumé du traitement des mutations ===")
    logger.info(f"Mutations conservées : {resume['mutations_conservees']}")
    logger.info(f"Mutations exclues : {resume['mutations_exclues']}")
    logger.info(f"Taux de conservation : {resume['taux_conservation']:.1f}%")

    return resume