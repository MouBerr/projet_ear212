"""
Module de recommandation immobilière.

Fonctions :
- is_commune_accessible() : vérifie si une commune est accessible
  selon le budget et la surface souhaitée
"""


def is_commune_accessible(
    budget: float,
    surface: float,
    prix_m2: float | None,
) -> bool | None:
    """
    Vérifie si une commune est accessible pour un budget et une surface donnés.

    Paramètres
    ----------
    budget : float
        Budget total disponible (en euros).
    surface : float
        Surface souhaitée (en m²).
    prix_m2 : float | None
        Prix médian au m² de la commune (None si données insuffisantes).

    Retourne
    --------
    bool | None
        True si accessible (budget >= surface * prix_m2),
        False sinon,
        None si prix_m2 est None (données insuffisantes).
    """
    if prix_m2 is None:
        return None

    return budget >= surface * prix_m2