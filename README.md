# Projet EAR212 — Où acheter avec mon budget en Île-de-France ?

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://projet-ear212.streamlit.app)

Analyse des prix immobiliers en Île-de-France à partir des données DVF (Demandes de Valeurs Foncières).  
Application interactive Streamlit + modèles de régression pour prédire les prix au m².

> **🔗 Lien direct :** [https://projet-ear212.streamlit.app](https://projet-ear212.streamlit.app)

## Table des matières

- [Objectif](#objectif)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Étapes du projet](#etapes-du-projet)
- [Données](#donnees)
- [Tests](#tests)
- [Résultats](#resultats)
- [Méthodologie](#methodologie)
- [Limites et améliorations](#limites-et-ameliorations)

## Objectif

Ce projet répond à la question : **"Où puis-je acheter un bien immobilier avec mon budget en Île-de-France ?"**

Il permet de :
1. Visualiser les communes accessibles selon un budget et une surface donnés
2. Comparer les prix au m² entre appartements et maisons
3. Prédire les prix à l'aide de modèles de régression
4. Analyser l'évolution des prix entre 2023 et 2024

## Structure du projet

```
projet_ear212/
├── app/
│   └── streamlit_app.py        # Application interactive Streamlit
├── data/
│   ├── raw/                    # Données DVF brutes (ignoré par git)
│   │   ├── 2023/
│   │   └── 2024/
│   ├── processed/              # Données transformées (ignoré par git)
│   └── external/               # Données externes (GeoJSON communes)
├── notebooks/                  # Notebooks Jupyter (exploration)
├── outputs/
│   ├── figures/                # Graphiques générés
│   └── tables/                 # Tableaux CSV générés
├── src/
│   ├── __init__.py
│   ├── config.py               # Configuration centralisée
│   ├── data_loader.py          # Chargement DVF et GeoJSON
│   ├── data_cleaning.py        # Nettoyage et filtrage
│   ├── mutation_processing.py  # Traitement des mutations complexes
│   ├── statistics.py           # Calculs statistiques par commune
│   ├── visualization.py        # Graphiques matplotlib/seaborn
│   ├── regression.py           # Modèles de régression (Étape 3A)
│   ├── comparaison_annees.py   # Comparaison 2023 vs 2024 (Étape 3B)
│   └── recommendation.py       # Logique d'accessibilité
├── tests/
│   ├── __init__.py
│   └── test_all.py             # Tests unitaires (20 tests)
├── main.py                     # Point d'entrée principal
├── requirements.txt            # Dépendances
├── .env.example                # Variables d'environnement
├── .gitignore
└── README.md
```

## Installation

### Prérequis

- Python 3.10 ou supérieur
- ~2 Go d'espace disque libre (données DVF)

### Étapes

```bash
# 1. Cloner le dépôt
git clone https://github.com/MouBerr/projet_ear212.git
cd projet_ear212

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. (Optionnel) Copier .env.example en .env
cp .env.example .env
```

## Utilisation

### Pipeline complet

```bash
# Étape 1 : Top 10 des communes les plus chères
python main.py --etape 1

# Étape 2 : Application Streamlit interactive
python main.py --etape 2

# Étape 3A : Modèles de régression
python main.py --etape 3

# Étape 3B : Comparaison 2023 vs 2024
python main.py --etape 3b

# Tout exécuter
python main.py --etape all --streamlit

# Lancer les tests
python main.py --etape tests
```

### Application Streamlit

```bash
# Depuis la racine du projet
streamlit run app/streamlit_app.py
```

L'application est accessible sur `http://localhost:8501`.

## Étapes du projet

### Étape 1 — Top 10 des communes les plus chères

Analyse exploratoire des données DVF 2024 :
- Chargement et filtrage des données Île-de-France
- Nettoyage (types valides, suppression des outliers)
- Traitement des mutations complexes (plusieurs lignes par transaction)
- Calcul du prix médian au m² par commune
- Classement des 10 communes les plus chères (appartements et maisons)

### Étape 2 — Carte interactive Streamlit

Application web permettant de :
- Définir un budget et une surface
- Choisir entre appartement, maison ou tous types
- Visualiser sur une carte Folium les communes accessibles (vert), non accessibles (rouge) ou avec données insuffisantes (gris)
- Consulter les détails de chaque commune (prix médian, nombre de transactions, quartiles)

### Étape 3A — Modèles de régression

Trois modèles comparés pour prédire le prix au m² :
1. **Régression Linéaire** — baseline simple
2. **Random Forest Regressor** — 100 arbres, profondeur max 15
3. **Gradient Boosting Regressor** — 100 estimateurs, learning rate 0.1

Features utilisées : surface, nombre de pièces, type de logement (one-hot), département (one-hot).

### Étape 3B — Comparaison 2023 vs 2024

Analyse de l'évolution des prix entre 2023 et 2024 :
- Chargement et traitement des deux années
- Calcul des variations de prix par commune
- Identification des plus fortes hausses et baisses
- Graphiques de corrélation et distribution des variations

## Données

### DVF (Demandes de Valeurs Foncières)

- **Source** : [data.gouv.fr](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/)
- **Périmètre** : Île-de-France (départements 75, 77, 78, 91, 92, 93, 94, 95)
- **Années** : 2023 (~130 000 logements) et 2024 (~114 000 logements)
- **Structure** : Depuis octobre 2026, les fichiers sont uniques par année (`full-YYYY.csv.gz`)

### Contours des communes

- **Source** : [geo.api.gouv.fr](https://geo.api.gouv.fr/communes)
- **Filtre** : Région Île-de-France (code 11), arrondissements municipaux inclus

## Tests

```bash
# Lancer tous les tests
python -m pytest tests/ -v

# Avec couverture
python -m pytest tests/ --cov=src -v
```

20 tests unitaires couvrant :
- Nettoyage des données (6 tests)
- Traitement des mutations (5 tests)
- Statistiques (3 tests)
- Chargement des données (3 tests)
- Module de recommandation (3 tests)

## Résultats

### Top 10 Appartements (2024)

| Rang | Commune | Prix médian |
|------|---------|-------------|
| 1 | Paris 6e | 14 228 €/m² |
| 2 | Paris 4e | 13 507 €/m² |
| 3 | Paris 7e | 13 077 €/m² |
| 4 | Paris 5e | 12 500 €/m² |
| 5 | Paris 3e | 12 000 €/m² |
| 6 | Paris 1er | 11 667 €/m² |
| 7 | Paris 2e | 11 500 €/m² |
| 8 | Paris 8e | 11 250 €/m² |
| 9 | Paris 10e | 10 833 €/m² |
| 10 | Paris 9e | 10 487 €/m² |

### Top 10 Maisons (2024)

| Rang | Commune | Prix médian |
|------|---------|-------------|
| 1 | Neuilly-sur-Seine | 16 577 €/m² |
| 2 | Paris 16e | 14 286 €/m² |
| 3 | Boulogne-Billancourt | 13 333 €/m² |
| 4 | Saint-Cloud | 12 500 €/m² |
| 5 | Sèvres | 12 000 €/m² |
| 6 | Suresnes | 11 667 €/m² |
| 7 | Garches | 11 538 €/m² |
| 8 | Marnes-la-Coquette | 11 111 €/m² |
| 9 | Rueil-Malmaison | 11 000 €/m² |
| 10 | Vincennes | 10 924 €/m² |

### Performances des modèles de régression

| Modèle | R² | MAE (€/m²) |
|--------|-----|-------------|
| Régression Linéaire | 0.13 | 1 751 |
| Random Forest | 0.16 | 1 753 |
| Gradient Boosting | 0.16 | 1 707 |

### Comparaison 2023 → 2024

- **819 communes** comparées
- **Variation médiane** : -4.9 % (baisse généralisée)
- Plus forte hausse : Évecquemont (+93 %)
- Plus forte baisse : Saint-Martin-de-Brethencourt (-40 %)

## Méthodologie

### Traitement des mutations

Les données DVF contiennent des mutations complexes où une seule transaction (id_mutation) peut concerner plusieurs biens. Notre approche :

1. **Filtrage des dépendances** : les locaux de type "Dépendance" sont exclus
2. **Comptage des logements principaux** par mutation
3. **Conservation** : mutations avec exactement 1 logement principal (Appartement ou Maison)
4. **Exclusion** : mutations avec plusieurs logements principaux (copropriétés, immeubles)

**Taux de conservation** : ~93 % des transactions valides sont conservées.

### Choix de la médiane

La médiane est préférée à la moyenne car :
- Robuste aux valeurs extrêmes (châteaux à plusieurs millions d'euros)
- Représente mieux le marché "typique" d'une commune
- Moins sensible aux petites séries de transactions

### Seuil minimum

Un seuil minimum de **5 transactions** par commune est appliqué pour garantir la fiabilité statistique des prix médians calculés.

## Limites et améliorations

### Limites actuelles

- **Features limitées** pour la régression : seulement 2 variables numériques (surface, pièces) + encodage catégoriel
- **R² modeste** (0.13-0.16) : le prix au m² dépend de nombreux facteurs non présents dans les données DVF (état du bien, étage, exposition, proximité transports, etc.)
- **Données 2024 partielles** : l'année n'est pas complète (114 000 vs 130 000 logements en 2023)
- **Pas de géocodage fin** : les coordonnées GPS des biens ne sont pas utilisées

### Pistes d'amélioration

- Ajouter des features externes (IRIS, distance aux transports, indicateurs socio-démographiques)
- Utiliser des modèles plus avancés (XGBoost, réseaux de neurones)
- Intégrer les données des années antérieures pour une analyse temporelle plus longue
- Géocoder précisément les biens pour des analyses de voisinage
- Interface utilisateur enrichie (filtres multiples, comparaison de communes)

## Licence

Projet académique — CNAM, UE EAR212 "Python & IA"

Données : DVF (Etalab) sous licence ouverte, contours communes (geo.api.gouv.fr)
