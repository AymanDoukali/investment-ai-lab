"""Test de la borne en capitalisation. Données SYNTHÉTIQUES écrites à la main (jamais utilisées pour un résultat)."""
import pandas as pd
import pytest

from ialab.universe.weights import missing_weight_by_year, norm_name


def test_norm_name_ignores_legal_suffixes_and_punctuation():
    assert norm_name("Apple, Inc.") == norm_name("APPLE INC") == "apple"
    assert norm_name("Johnson & Johnson") == "johnson and johnson"


def test_missing_weight_known_answer():
    # 3 membres le 2020-01-02 : A (prix), B (sans prix), C (sans prix, absent du jeu de poids)
    md = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"] * 3), "ticker": ["A", "B", "C"],
                       "has_price": [True, False, False]})
    names = {"A": "Alpha Corp.", "B": "Beta Inc", "C": "Gamma Ltd"}
    weights = {2020: pd.DataFrame({"Company": ["Alpha Corporation", "Beta, Inc.", "Delta Co"], "Weight": [60.0, 10.0, 30.0]})}
    out = missing_weight_by_year(md, names, weights, [2020]).loc[2020]
    assert out["part en nombre (%)"] == pytest.approx(200 / 3)
    assert out["poids sans prix, borne basse (%)"] == 10.0          # seul B est apparié
    assert out["estimation si non-apparié proportionnel (%)"] == pytest.approx(100 * 10 / 70)
    assert out["poids du jeu non apparié (%)"] == pytest.approx(30.0)  # Delta
