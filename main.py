"""
Point d'entree principal du projet EAR212.

Lancement : python main.py

Ce script execute les etapes suivantes :
1. Telechargement et chargement des donnees DVF
2. Nettoyage et filtrage
3. Traitement des mutations
4. Calcul des prix au m2 par commune
5. Generation des tableaux et graphiques
6. Lancement de l'application Streamlit (si demande)
"""

import argparse
import logging
import sys
from pathlib import Path

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_etape1():
    """
    Execute l'etape 1 : Top 10 des communes les plus cheres.
    """
    from src.data_loader import load_dvf, download_communes_geojson
    from src.data_cleaning import filter_valid_transactions, clean_types, remove_outliers
    from src.mutation_processing import process_mutations, get_mutation_summary
    from src.statistics import get_top_10_expensive, generate_summary_table

    print("=" * 60)
    print("ETAPE 1 : Top 10 des communes les plus cheres")
    print("=" * 60)

    # 1. Chargement
    print("\n[1/5] Chargement des donnees DVF 2024...")
    df = load_dvf(2024)

    # 2. Nettoyage
    print("\n[2/5] Nettoyage des donnees...")
    df = clean_types(df)
    df = filter_valid_transactions(df)
    df = remove_outliers(df)

    # 3. Traitement des mutations
    print("\n[3/5] Traitement des mutations...")
    df_processed = process_mutations(df)
    resume = get_mutation_summary(df, df_processed)

    # 4. Top 10
    print("\n[4/5] Calcul des prix au m2 par commune...")
    top10_app = get_top_10_expensive(df_processed, "Appartement")
    top10_maison = get_top_10_expensive(df_processed, "Maison")

    # 5. Sauvegarde des resultats
    print("\n[5/5] Sauvegarde des resultats...")
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    # Tableaux CSV
    top10_app.to_csv(output_dir / "tables" / "top10_appartements.csv", index=True)
    top10_maison.to_csv(output_dir / "tables" / "top10_maisons.csv", index=True)

    # Tableau recapitulatif
    summary = generate_summary_table(top10_app, top10_maison)
    summary.to_csv(output_dir / "tables" / "comparatif_appart_maison.csv", index=False)

    print("\n" + "=" * 60)
    print("RESULTATS - Top 10 Appartements")
    print("=" * 60)
    print(top10_app[["nom_commune", "prix_m2_median", "nb_transactions"]].to_string())

    print("\n" + "=" * 60)
    print("RESULTATS - Top 10 Maisons")
    print("=" * 60)
    print(top10_maison[["nom_commune", "prix_m2_median", "nb_transactions"]].to_string())

    print("\nResultats sauvegardes dans outputs/tables/")

    return df_processed


def run_etape2(df=None):
    """
    Lance l'application Streamlit pour l'etape 2.
    """
    import subprocess
    import sys

    print("Lancement de l'application Streamlit...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"])


def run_etape3(df=None):
    """
    Execute l'etape 3A : modeles de regression.
    """
    if df is None:
        from src.data_loader import load_dvf
        from src.data_cleaning import filter_valid_transactions, clean_types, remove_outliers
        from src.mutation_processing import process_mutations

        print("\nChargement des donnees...")
        df = load_dvf(2024)
        df = clean_types(df)
        df = filter_valid_transactions(df)
        df = remove_outliers(df)
        df = process_mutations(df)

    from src.regression import run_etape3 as run_regression
    return run_regression(df)


def run_etape3b():
    """
    Execute l'etape 3B : comparaison 2023 vs 2024.
    """
    from src.comparaison_annees import run_etape3b as run_comparaison
    return run_comparaison()


def run_tests():
    """
    Lance les tests avec pytest.
    """
    import subprocess
    import sys

    print("Lancement des tests...")
    result = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"])
    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description="Projet EAR212 - Ou acheter avec mon budget en Ile-de-France ?"
    )
    parser.add_argument(
        "--etape",
        type=str,
        choices=["1", "2", "3", "3b", "tests", "all"],
        default="1",
        help="Etape a executer (defaut: 1)",
    )
    parser.add_argument(
        "--streamlit",
        action="store_true",
        help="Lancer l'application Streamlit apres le traitement",
    )

    args = parser.parse_args()

    if args.etape == "tests":
        sys.exit(run_tests())

    if args.etape in ("1", "all"):
        df = run_etape1()
    else:
        df = None

    if args.etape == "2" or (args.etape == "all" and args.streamlit):
        run_etape2(df)

    if args.etape == "3" or (args.etape == "all" and df is not None):
        run_etape3(df)

    if args.etape == "3b" or args.etape == "all":
        run_etape3b()

    print("\nProjet EAR212 - Termine avec succes !")


if __name__ == "__main__":
    main()
