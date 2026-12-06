"""Tests de la cible et des variables (D13). Données SYNTHÉTIQUES écrites à la main, jamais utilisées pour un résultat."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ialab.config import FeaturesConfig
from ialab.features.panel import build_panel, exclusion_report, wide_prices

FC = FeaturesConfig(horizons=[2], entry_lag=1, momentum_window=5, momentum_skip=2, reversal_window=2,
                    vol_window=3, panel_path=Path("unused"))
# Calendrier avec un trou (2020-01-08 férié) : les horizons se comptent en séances, pas en jours.
CAL = pd.bdate_range("2020-01-01", periods=14).drop(pd.Timestamp("2020-01-08"))


def synthetic(cal=CAL, tickers=("A", "B", "C")):
    rng = np.random.default_rng(0)
    px = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (len(cal), len(tickers))), axis=0),
                      index=cal, columns=list(tickers))
    return px


def to_inputs(px):
    prices = px.stack().rename("adj_close").rename_axis(["date", "ticker"]).reset_index()
    prices["volume"] = 1000.0
    md = prices[["date", "ticker"]].assign(has_price=True)
    return md, prices


def test_target_known_answer_counts_sessions_and_enters_at_t_plus_1():
    px = synthetic()
    md, prices = to_inputs(px)
    panel = build_panel(md, prices, px.index, FC).set_index(["date", "ticker"])
    t = 3  # séance d'indice 3 ; entrée à t+1 = 4, sortie à t+1+2 = 6
    expected = px["A"].iloc[6] / px["A"].iloc[4] - 1
    assert panel.loc[(px.index[t], "A"), "fwd_ret_2"] == pytest.approx(expected)


def test_target_ignores_price_at_t():
    px = synthetic()
    md, prices = to_inputs(px)
    base = build_panel(md, prices, px.index, FC).set_index(["date", "ticker"])["fwd_ret_2"]
    px2 = px.copy()
    px2.iloc[3] *= 5  # on change le prix de la séance t=3 : la cible de t=3 ne doit pas bouger
    md2, prices2 = to_inputs(px2)
    new = build_panel(md2, prices2, px2.index, FC).set_index(["date", "ticker"])["fwd_ret_2"]
    assert new.loc[(px.index[3], "A")] == pytest.approx(base.loc[(px.index[3], "A")])


def test_missing_entry_or_exit_price_gives_empty_target_without_filling():
    px = synthetic()
    px.iloc[4, 0] = np.nan  # A sans prix à la séance 4
    md, prices = to_inputs(px)  # stack() écarte la ligne (séance 4, A) : A n'a simplement pas de prix ce jour-là
    panel = build_panel(md, prices, px.index, FC).set_index(["date", "ticker"])["fwd_ret_2"]
    assert np.isnan(panel.loc[(px.index[3], "A")])  # entrée (t+1 = 4) manquante
    assert np.isnan(panel.loc[(px.index[1], "A")])  # sortie (t+3 = 4) manquante
    assert not np.isnan(panel.loc[(px.index[3], "B")])  # les autres titres ne sont pas touchés


def test_features_do_not_look_ahead():
    px = synthetic()
    md, prices = to_inputs(px)
    full = build_panel(md, prices, px.index, FC).set_index(["date", "ticker"])
    cut = px.index[9]  # on coupe l'histoire à la séance 9 : les variables jusqu'à 9 doivent être identiques
    pxc = px.loc[:cut]
    mdc, pricesc = to_inputs(pxc)
    part = build_panel(mdc, pricesc, pxc.index, FC).set_index(["date", "ticker"])
    cols = ["mom", "rev", "vol", "mom_rank", "rev_rank", "vol_rank"]
    pd.testing.assert_frame_equal(full.loc[part.index, cols], part[cols])


def test_target_is_daily_percentile_rank():
    px = synthetic()
    md, prices = to_inputs(px)
    panel = build_panel(md, prices, px.index, FC)
    day = panel[panel["date"] == px.index[3]].sort_values("fwd_ret_2")
    assert day["target_2"].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])  # 3 titres : rangs 1/3, 2/3, 1
    assert panel["target_2"].dropna().between(0, 1).all() and (panel["target_2"].dropna() > 0).all()


def test_schema_and_end_of_history():
    px = synthetic()
    md, prices = to_inputs(px)
    panel = build_panel(md, prices, px.index, FC)
    assert not panel.duplicated(["date", "ticker"]).any()
    assert {"mom", "rev", "vol", "mom_rank", "rev_rank", "vol_rank", "fwd_ret_2", "target_2"} <= set(panel.columns)
    # les 1 + 2 dernières séances n'ont pas de prix futur : pas de cible, jamais de report
    assert panel[panel["date"] >= px.index[-3]]["target_2"].isna().all()
    rep = exclusion_report(panel, 2)
    assert rep["jours-membres"].sum() == len(panel)


def test_wide_prices_rejects_bad_inputs():
    px = synthetic()
    _, prices = to_inputs(px)
    with pytest.raises(ValueError):
        wide_prices(prices, px.index[::-1])  # calendrier non trié
    bad = prices.copy()
    bad.loc[0, "adj_close"] = -1.0
    with pytest.raises(ValueError):
        wide_prices(bad, px.index)


def test_zero_volume_price_is_treated_as_missing_everywhere():
    px = synthetic()
    md, prices = to_inputs(px)
    prices.loc[(prices["ticker"] == "A") & (prices["date"] == px.index[5]), "volume"] = 0.0
    panel = build_panel(md, prices, px.index, FC).set_index(["date", "ticker"])
    day5 = panel.loc[(px.index[5], "A")]
    assert day5["zero_volume"] and not day5["has_price"] and np.isnan(day5["target_2"]) and np.isnan(day5["rev"])
    assert np.isnan(panel.loc[(px.index[4], "A"), "fwd_ret_2"])  # entrée à t+1 = 5 : prix écarté
    assert np.isnan(panel.loc[(px.index[2], "A"), "fwd_ret_2"])  # sortie à t+3 = 5 : prix écarté
    assert panel.loc[(px.index[5], "B"), "has_price"] and panel["zero_volume"].sum() == 1


def test_row_without_price_at_t_has_no_features_nor_target():
    px = synthetic()
    md, prices = to_inputs(px)
    prices = prices[~((prices["ticker"] == "A") & (prices["date"] == px.index[6]))]  # A sans prix à t=6
    md.loc[(md["ticker"] == "A") & (md["date"] == px.index[6]), "has_price"] = False  # mais toujours membre
    panel = build_panel(md, prices, px.index, FC).set_index(["date", "ticker"])
    row = panel.loc[(px.index[6], "A")]
    assert row[["mom", "rev", "vol", "fwd_ret_2", "target_2", "mom_rank"]].isna().all()  # mom aurait été calculable sans le masque
    assert panel.loc[(px.index[6], "B"), "target_2"] > 0
