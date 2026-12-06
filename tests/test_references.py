"""Tests des références naïves. Données SYNTHÉTIQUES écrites à la main, jamais utilisées pour un résultat."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ialab.baselines.references import add_reference_scores, evaluate
from ialab.config import FeaturesConfig, ValidationConfig
from ialab.validation.splits import make_split

FC = FeaturesConfig(horizons=[5], entry_lag=1, momentum_window=252, momentum_skip=21, reversal_window=5,
                    vol_window=20, panel_path=Path("unused"))
VC = ValidationConfig(lock_start="2022-10-24", first_test_year=2020, min_stocks_per_day=3, nw_lag=5)
CAL = pd.bdate_range("2018-01-01", "2023-03-31")
SPLIT = make_split(CAL, "2019-01-01", FC, VC)


def _panel(with_lock=False):
    rng = np.random.default_rng(0)
    dates = CAL[(CAL >= "2019-01-01") & (CAL <= (CAL[-1] if with_lock else SPLIT.dev_end))]
    rows = []
    for d in dates:
        mom = rng.permutation(6) / 6 + 1 / 6  # rangs du jour ; le retournement est construit à l'envers du momentum
        for i in range(6):
            ok = not (d.year == 2021 and i == 0)  # le titre 0 n'a pas de prix toute l'année 2021
            rows.append((d, f"T{i}", ok, mom[i] if ok else np.nan, (7 / 6 - mom[i]) if ok else np.nan,
                         0.01 * mom[i] if ok else np.nan))  # rendement croissant avec mom : momentum parfait
    return pd.DataFrame(rows, columns=["date", "ticker", "has_price", "mom_rank", "rev_rank", "fwd_ret_5"])


def test_scores_have_the_fixed_signs():
    p = add_reference_scores(_panel())
    assert p["score_momentum"].equals(p["mom_rank"])  # momentum : plus c'est haut, mieux c'est
    assert (p["score_retournement"].dropna() == -p["rev_rank"].dropna()).all()  # retournement : signe inversé d'avance
    assert (p["score_nul"] == 0).all()


def test_known_answers_and_undefined_constant_score():
    res = evaluate(add_reference_scores(_panel()), SPLIT, VC, 5)
    tous = res[(res["pli"] == "tous") & (res["méthode"] == "spearman")].set_index("score")
    assert tous.loc["score_momentum", "IC moyen"] == pytest.approx(1.0)
    # rev_rank bas (titre en baisse) <=> rendement futur haut ici : le signe moins le remet dans le bon sens
    assert tous.loc["score_retournement", "IC moyen"] == pytest.approx(1.0)
    assert tous.loc["score_nul", "jours"] == 0 and np.isnan(tous.loc["score_nul", "IC moyen"])  # indéfini, pas 0


def test_pooled_row_and_missing_share():
    res = evaluate(add_reference_scores(_panel()), SPLIT, VC, 5)
    m = res[(res["score"] == "score_momentum") & (res["méthode"] == "pearson")].set_index("pli")
    assert m.loc["tous", "jours"] == m.drop("tous")["jours"].sum()
    assert m.loc["2021", "sans prix (%)"] == pytest.approx(100 / 6) and m.loc["2020", "sans prix (%)"] == 0


def test_lock_period_rows_are_refused():
    with pytest.raises(ValueError):
        evaluate(add_reference_scores(_panel(with_lock=True)), SPLIT, VC, 5)
