"""
Tests unitaires pour le projet EAR212.

Utilise des donnees synthetiques pour tester chaque module.
"""

import math

import numpy as np
import pandas as pd
import pytest


# =============================================================================
# Fixtures : jeux de donnees synthetiques
# =============================================================================

@pytest.fixture
def df_simple():
    """Mutation simple : 1 ligne = 1 appartement."""
    return pd.DataFrame({
        "id_mutation": ["MUT001"],
        "date_mutation": ["2024-01-15"],
        "valeur_fonciere": [250000.0],
        "surface_reelle_bati": [50.0],
        "type_local": ["Appartement"],
        "code_commune": ["75056"],
        "nom_commune": ["Paris"],
        "code_departement": ["75"],
        "nombre_pieces_principales": [3],
        "surface_terrain": [np.nan],
    })


@pytest.fixture
def df_mutation_complexe():
    """Mutation complexe : 1 maison + 1 garage (2 lignes, 1 logement principal)."""
    return pd.DataFrame({
        "id_mutation": ["MUT002", "MUT002"],
        "date_mutation": ["2024-02-01", "2024-02-01"],
        "valeur_fonciere": [350000.0, 350000.0],
        "surface_reelle_bati": [100.0, 0.0],
        "type_local": ["Maison", "Dependance"],
        "code_commune": ["92012", "92012"],
        "nom_commune": ["Boulogne-Billancourt", "Boulogne-Billancourt"],
        "code_departement": ["92", "92"],
        "nombre_pieces_principales": [5, 0],
        "surface_terrain": [300.0, np.nan],
    })


@pytest.fixture
def df_mutation_2_logements():
    """Mutation avec 2 logements principaux (a exclure)."""
    return pd.DataFrame({
        "id_mutation": ["MUT003", "MUT003"],
        "date_mutation": ["2024-03-01", "2024-03-01"],
        "valeur_fonciere": [500000.0, 500000.0],
        "surface_reelle_bati": [70.0, 60.0],
        "type_local": ["Appartement", "Appartement"],
        "code_commune": ["75056", "75056"],
        "nom_commune": ["Paris", "Paris"],
        "code_departement": ["75", "75"],
        "nombre_pieces_principales": [3, 2],
        "surface_terrain": [np.nan, np.nan],
    })


@pytest.fixture
def df_mutations_melange():
    """Melange de differents types de mutations."""
    simple = pd.DataFrame({
        "id_mutation": ["MUT100", "MUT101", "MUT102"],
        "valeur_fonciere": [200000.0, 300000.0, 500000.0],
        "surface_reelle_bati": [40.0, 60.0, 80.0],
        "type_local": ["Appartement", "Appartement", "Maison"],
        "code_commune": ["75056", "75056", "92012"],
        "nom_commune": ["Paris", "Paris", "Boulogne-Billancourt"],
        "code_departement": ["75", "75", "92"],
        "date_mutation": ["2024-01-01", "2024-01-15", "2024-02-01"],
        "nombre_pieces_principales": [2, 3, 5],
        "surface_terrain": [np.nan, np.nan, 200.0],
    })
    complexe = pd.DataFrame({
        "id_mutation": ["MUT200", "MUT200", "MUT201", "MUT201"],
        "valeur_fonciere": [400000.0, 400000.0, 600000.0, 600000.0],
        "surface_reelle_bati": [90.0, 0.0, 50.0, 50.0],
        "type_local": ["Maison", "Dependance", "Appartement", "Appartement"],
        "code_commune": ["92012", "92012", "75056", "75056"],
        "nom_commune": ["Boulogne-Billancourt", "Boulogne-Billancourt", "Paris", "Paris"],
        "code_departement": ["92", "92", "75", "75"],
        "date_mutation": ["2024-02-15", "2024-02-15", "2024-03-01", "2024-03-01"],
        "nombre_pieces_principales": [5, 0, 3, 2],
        "surface_terrain": [400.0, np.nan, np.nan, np.nan],
    })
    return pd.concat([simple, complexe], ignore_index=True)


# =============================================================================
# Tests du module data_cleaning
# =============================================================================

class TestDataCleaning:
    def test_filter_valid_transactions_garde_appartement(self, df_simple):
        from src.data_cleaning import filter_valid_transactions
        result = filter_valid_transactions(df_simple)
        assert len(result) == 1
        assert result.iloc[0]["type_local"] == "Appartement"

    def test_filter_valid_transactions_exclut_dependance(self):
        from src.data_cleaning import filter_valid_transactions
        df = pd.DataFrame({
            "id_mutation": ["MUT010"],
            "valeur_fonciere": [100000.0],
            "surface_reelle_bati": [0.0],
            "type_local": ["Dependance"],
            "code_commune": ["75056"],
            "nom_commune": ["Paris"],
            "code_departement": ["75"],
        })
        result = filter_valid_transactions(df)
        assert len(result) == 0

    def test_filter_valid_transactions_exclut_valeur_nulle(self):
        from src.data_cleaning import filter_valid_transactions
        df = pd.DataFrame({
            "id_mutation": ["MUT011"],
            "valeur_fonciere": [0.0],
            "surface_reelle_bati": [50.0],
            "type_local": ["Appartement"],
            "code_commune": ["75056"],
            "nom_commune": ["Paris"],
            "code_departement": ["75"],
        })
        result = filter_valid_transactions(df)
        assert len(result) == 0

    def test_remove_outliers_prix_extreme(self):
        from src.data_cleaning import remove_outliers
        df = pd.DataFrame({
            "valeur_fonciere": [100000.0, 100000000.0, 500.0],
            "surface_reelle_bati": [50.0, 100.0, 10.0],
            "type_local": ["Appartement", "Maison", "Appartement"],
        })
        result = remove_outliers(df)
        assert len(result) == 1  # Seul le premier est dans les bornes

    def test_clean_types_normalise(self):
        from src.data_cleaning import clean_types
        df = pd.DataFrame({"type_local": ["  appartement  ", "MAISON", "Dependance"]})
        result = clean_types(df)
        assert result.iloc[0]["type_local"] == "Appartement"
        assert result.iloc[1]["type_local"] == "Maison"

    def test_compute_price_per_sqm(self, df_simple):
        from src.data_cleaning import compute_price_per_sqm
        result = compute_price_per_sqm(df_simple)
        assert result.iloc[0]["prix_m2"] == 5000.0  # 250000 / 50


# =============================================================================
# Tests du module mutation_processing
# =============================================================================

class TestMutationProcessing:
    def test_mutation_simple_conservee(self, df_simple):
        from src.mutation_processing import process_mutations
        result = process_mutations(df_simple)
        assert len(result) == 1
        assert result.iloc[0]["id_mutation"] == "MUT001"
        assert result.iloc[0]["prix_m2"] == 5000.0

    def test_mutation_complexe_1_logement_conservee(self, df_mutation_complexe):
        from src.mutation_processing import process_mutations
        result = process_mutations(df_mutation_complexe)
        assert len(result) == 1  # 1 maison conservee, dependance exclue
        assert result.iloc[0]["type_local"] == "Maison"
        assert result.iloc[0]["prix_m2"] == 3500.0  # 350000 / 100

    def test_mutation_2_logements_exclue(self, df_mutation_2_logements):
        from src.mutation_processing import process_mutations
        result = process_mutations(df_mutation_2_logements)
        assert len(result) == 0  # Exclue car 2 appartements

    def test_analyze_mutation_structure(self, df_mutations_melange):
        from src.mutation_processing import analyze_mutation_structure
        stats = analyze_mutation_structure(df_mutations_melange)
        assert stats["total_mutations"] == 5
        assert stats["mutations_1_ligne"] == 3
        assert stats["mutations_plusieurs_lignes"] == 2

    def test_get_mutation_summary(self, df_mutations_melange):
        from src.mutation_processing import process_mutations, get_mutation_summary
        processed = process_mutations(df_mutations_melange)
        summary = get_mutation_summary(df_mutations_melange, processed)
        assert summary["mutations_conservees"] == 4  # 3 simples + 1 complexe avec 1 logement
        assert summary["mutations_exclues"] == 1  # 1 mutation avec 2 logements


# =============================================================================
# Tests du module statistics
# =============================================================================

class TestStatistics:
    def test_compute_median_price_per_commune(self, df_mutations_melange):
        from src.mutation_processing import process_mutations
        from src.statistics import compute_median_price_per_commune

        processed = process_mutations(df_mutations_melange)
        stats = compute_median_price_per_commune(processed, seuil_min=1)

        assert len(stats) > 0
        assert "prix_m2_median" in stats.columns
        assert "nb_transactions" in stats.columns

    def test_get_top_10_expensive(self, df_mutations_melange):
        from src.mutation_processing import process_mutations
        from src.statistics import get_top_10_expensive

        processed = process_mutations(df_mutations_melange)
        top10 = get_top_10_expensive(processed, seuil_min=1)

        assert len(top10) <= 10
        assert top10.index[0] == 1  # Classement commence a 1

    def test_seuil_minimum_transactions(self):
        from src.statistics import compute_median_price_per_commune
        df = pd.DataFrame({
            "code_commune": ["75056"] * 3 + ["92012"] * 2,
            "nom_commune": ["Paris"] * 3 + ["Boulogne"] * 2,
            "prix_m2": [5000, 6000, 5500, 4000, 4500],
            "type_local": ["Appartement"] * 5,
        })
        stats = compute_median_price_per_commune(df, seuil_min=3)
        assert len(stats) == 1  # Seul Paris a >= 3 transactions
        assert stats.iloc[0]["code_commune"] == "75056"


# =============================================================================
# Tests du module data_loader
# =============================================================================

class TestDataLoader:
    def test_download_dvf_annee_invalide(self):
        from src.data_loader import download_dvf
        with pytest.raises(ValueError, match="Année non supportée"):
            download_dvf(2020)

    def test_download_communes_geojson(self):
        from src.data_loader import download_communes_geojson
        chemin = download_communes_geojson()
        assert chemin.exists()
        assert chemin.suffix == ".geojson"

    def test_load_communes_geojson(self):
        from src.data_loader import load_communes_geojson
        data = load_communes_geojson()
        assert "features" in data
        assert len(data["features"]) > 0
        # Verifier la structure d'une feature
        feature = data["features"][0]
        assert "properties" in feature
        assert "geometry" in feature
        assert "code" in feature["properties"]


# =============================================================================
# Tests du module recommendation (a developper)
# =============================================================================

class TestRecommendation:
    def test_commune_accessible(self):
        from src.recommendation import is_commune_accessible
        assert is_commune_accessible(
            budget=300000,
            surface=50,
            prix_m2=5000,
        ) is True

    def test_commune_non_accessible(self):
        from src.recommendation import is_commune_accessible
        assert is_commune_accessible(
            budget=200000,
            surface=50,
            prix_m2=5000,
        ) is False

    def test_commune_donnees_insuffisantes(self):
        from src.recommendation import is_commune_accessible
        assert is_commune_accessible(
            budget=300000,
            surface=50,
            prix_m2=None,
        ) is None
