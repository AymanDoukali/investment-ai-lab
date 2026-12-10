"""Tests des jeux de variables (D17). Données SYNTHÉTIQUES écrites à la main, sauf le test d'accord avec le panel (fixture réelle)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ialab.config import FeaturesConfig, load_config
from ialab.features import sets as S
from ialab.features.panel import build_fixture_panel

FC = FeaturesConfig(horizons=[5], entry_lag=1, momentum_window=252, momentum_skip=21, reversal_window=5,
                    vol_window=20, panel_path=Path("unused"))
CAL = pd.bdate_range("2020-01-01", periods=420)


def _prices(seed=0, n=4):
    """Marches aléatoires SYNTHÉTIQUES : high >= max(open, close), low <= min(open, close), facteur d'ajustement variable."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, len(CAL))))
        open_ = close * np.exp(rng.normal(0, 0.005, len(CAL)))
        high = np.maximum(open_, close) * (1 + rng.random(len(CAL)) * 0.01)
        low = np.minimum(open_, close) * (1 - rng.random(len(CAL)) * 0.01)
        f = np.linspace(0.9, 1.0, len(CAL))  # dividendes passés : adj_close < close avant
        vol = rng.integers(1_000, 100_000, len(CAL))
        rows.append(pd.DataFrame({"date": CAL, "ticker": f"T{k}", "open": open_, "high": high, "low": low, "close": close,
                                  "adj_close": close * f, "volume": vol}))
    return pd.concat(rows, ignore_index=True)


def _wide(c_by_ticker: dict, h_add=1.0, l_sub=1.0, o_sub=0.5, vol=1000.0):
    c = pd.DataFrame(c_by_ticker, index=CAL[:len(next(iter(c_by_ticker.values())))])
    return {"open": c - o_sub, "high": c + h_add, "low": c - l_sub, "close": c, "volume": c * 0 + vol}


def test_set_sizes_and_names():
    a = S.feature_names("alpha158")
    assert len(a) == 157 and len(set(a)) == 157  # 158 de Qlib moins VWAP0 (pas de VWAP chez yfinance)
    assert "VWAP0" not in a and {"KMID", "OPEN0", "ROC5", "BETA60", "VSUMD60", "CORD20", "IMXD30"} <= set(a)
    assert S.feature_names("base3") == ["mom", "rev", "vol"]
    p = S.feature_names("prix12")
    assert len(p) == 12 and p[:3] == ["mom", "rev", "vol"]
    with pytest.raises(ValueError):
        S.specs("inconnu")


@pytest.mark.parametrize("name", S.SET_NAMES + ("prix12ctx",))
def test_no_feature_looks_into_the_future(name):
    # Couper les données après `cut` ne doit rien changer, jusqu'à `cut`, pour AUCUNE variable.
    w = S.ohlcv_wide(_prices(), CAL)
    audit = S.leak_audit(name, w, FC, CAL[330])
    assert audit["ok"].all(), audit[~audit["ok"]]
    assert (audit.index == S.feature_names(name)).all()


def test_leak_audit_catches_a_leaking_feature(monkeypatch):
    # Contrôle du contrôle : une variable qui lit le lendemain doit être attrapée.
    monkeypatch.setitem(S._SPECS, "fuite", lambda: [S.Spec("demain", "adj[t+1]", lambda x: x.c.shift(-1))])
    audit = S.leak_audit("fuite", S.ohlcv_wide(_prices(), CAL), FC, CAL[330])
    assert not audit["ok"].any()


def test_known_answers_on_straight_line_prices():
    w = _wide({"A": 100 + np.arange(80.0), "B": 200 + 2 * np.arange(80.0)})
    r = S.raw_features("alpha158", w, FC)
    for t, slope in (("A", 1.0), ("B", 2.0)):
        c = w["close"][t].iloc[-1]
        assert r["BETA5"][t].iloc[-1] == pytest.approx(slope / c)  # pente de la droite / prix
        assert r["RSQR5"][t].iloc[-1] == pytest.approx(1.0)  # droite parfaite
        assert r["RESI5"][t].iloc[-1] == pytest.approx(0.0, abs=1e-9)
        assert r["ROC5"][t].iloc[-1] == pytest.approx((c - 5 * slope) / c)  # prix d'il y a 5 séances / prix du jour
        assert r["MA5"][t].iloc[-1] == pytest.approx((c - 2 * slope) / c)  # moyenne de c-4s..c
        assert r["CNTP5"][t].iloc[-1] == 1 and r["CNTN5"][t].iloc[-1] == 0 and r["CNTD5"][t].iloc[-1] == 1
        assert r["SUMP5"][t].iloc[-1] == pytest.approx(1.0) and r["SUMN5"][t].iloc[-1] == pytest.approx(0.0, abs=1e-9)
        assert r["IMAX5"][t].iloc[-1] == 1.0 and r["IMIN5"][t].iloc[-1] == pytest.approx(1 / 5)  # plus haut aujourd'hui, plus bas le plus ancien
        o = c - 0.5
        assert r["KMID"][t].iloc[-1] == pytest.approx(0.5 / o) and r["KLEN"][t].iloc[-1] == pytest.approx(2.0 / o)
    assert r["BETA5"].iloc[:4].isna().all().all()  # fenêtre incomplète : vide, jamais une valeur partielle


def test_missing_price_is_missing_not_false():
    c = 100 + np.arange(40.0)
    c[20] = np.nan
    r = S.raw_features("alpha158", _wide({"A": c}), FC)
    assert np.isnan(r["CNTP5"]["A"].iloc[20:25]).all()  # le jour manquant contamine 5 fenêtres (t et t+1 pour la comparaison)
    assert r["CNTP5"]["A"].iloc[26] == 1.0  # puis tout redevient normal
    assert np.isnan(r["ROC5"]["A"].iloc[20])


def test_ohlcv_wide_applies_adjustment_and_zero_volume():
    p = _prices(n=1)
    p.loc[10, "volume"] = 0
    w = S.ohlcv_wide(p, CAL)
    f = p["adj_close"] / p["close"]
    assert w["high"]["T0"].iloc[50] == pytest.approx(p["high"].iloc[50] * f.iloc[50])  # même échelle que adj_close
    assert all(np.isnan(w[k]["T0"].iloc[10]) for k in w)  # volume nul : tout le jour est manquant (D14)
    assert w["close"]["T0"].iloc[11] == pytest.approx(p["adj_close"].iloc[11])


def test_base3_ranks_match_the_panel_of_increment_3():
    cfg = load_config()
    panel, prices, full = build_fixture_panel(cfg)
    f, audit = S.build_feature_set("base3", panel, S.ohlcv_wide(prices, full), cfg.features)
    assert (f["date"].to_numpy() == panel["date"].to_numpy()).all() and (f["ticker"].to_numpy() == panel["ticker"].to_numpy()).all()
    for c in ("mom", "rev", "vol"):
        assert np.allclose(f[c].to_numpy(), panel[f"{c}_rank"].to_numpy(), atol=1e-6, equal_nan=True)  # même rang qu'au D13
    assert set(audit.columns) >= {"formule", "vides (%)", "infinis"}


def test_prix12ctx_is_prix12_plus_twelve_windowed_variables():
    names = S.feature_names("prix12ctx")
    assert names[:12] == S.feature_names("prix12") and len(names) == 24 and len(set(names)) == 24
    assert set(names[12:]) == {f"{k}{d}" for k in ("dvol", "beta", "ivol") for d in (5, 20, 60, 252)}
    assert "prix12ctx" not in S.SET_NAMES  # le défaut des lignes de commande du socle ne change pas


def test_ctx_features_do_not_look_ahead_even_with_a_membership_mask():
    # Le « marché » est calculé sur les membres du jour : le masque doit lui aussi être coupé, et rien ne doit fuir.
    w = S.ohlcv_wide(_prices(), CAL)
    usable = pd.DataFrame(True, index=CAL, columns=w["close"].columns)
    usable.loc[CAL[:200], "T3"] = False  # T3 entre dans l'univers au jour 200
    audit = S.leak_audit("prix12ctx", w, FC, CAL[330], usable=usable)
    assert audit["ok"].all(), audit[~audit["ok"]]


def test_beta_and_ivol_on_a_known_answer_and_market_uses_members_only():
    # B et C sont les membres : le marché est leur moyenne. A (hors univers) a exactement 2 x le rendement du marché.
    # Réponse connue : bêta de A = 2, risque propre = 0 ; A n'entre pas dans le marché (sinon le bêta ne vaudrait pas 2).
    rng = np.random.default_rng(1)
    n = len(CAL)
    rb, rc_ = rng.normal(0, 0.01, n), rng.normal(0, 0.01, n)
    rm = (rb + rc_) / 2
    prices = []
    for tk, r in (("A", 2 * rm), ("B", rb), ("C", rc_)):
        c = 100 * np.cumprod(1 + np.r_[0.0, r[1:]])
        prices.append(pd.DataFrame({"date": CAL, "ticker": tk, "open": c, "high": c, "low": c, "close": c, "adj_close": c, "volume": 1000}))
    w = S.ohlcv_wide(pd.concat(prices, ignore_index=True), CAL)
    usable = pd.DataFrame({"A": False, "B": True, "C": True}, index=CAL)
    r = S.raw_features("prix12ctx", w, FC, usable)
    assert np.allclose(r["beta20"]["A"].iloc[30:], 2.0, atol=1e-6)
    assert np.allclose(r["ivol20"]["A"].iloc[30:], 0.0, atol=1e-6)
    assert r["beta20"]["A"].iloc[:20].isna().all() and r["beta20"]["A"].iloc[20:].notna().all()  # fenêtre complète exigée (le jour 0 n'a pas de rendement)
    assert np.isfinite(r["ivol20"]["B"].iloc[30:]).all() and (r["ivol20"]["B"].iloc[30:] > 0).all()  # B est dans son propre marché mais pas parfaitement corrélé à lui


def test_dvol_uses_the_raw_close_and_ignores_future_dividend_adjustments():
    # adj_close / close dépend des dividendes à venir : multiplier adj_close ne doit RIEN changer à dvol.
    p = _prices(n=2)
    a = S.raw_features("prix12ctx", S.ohlcv_wide(p, CAL), FC)["dvol20"]
    p2 = p.copy()
    p2["adj_close"] = p2["adj_close"] * np.where(p2["ticker"] == "T0", 0.5, 0.8)
    b = S.raw_features("prix12ctx", S.ohlcv_wide(p2, CAL), FC)["dvol20"]
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)
    t0 = p[p["ticker"] == "T0"].reset_index(drop=True)
    assert a["T0"].iloc[100] == pytest.approx((t0["close"] * t0["volume"]).iloc[81:101].mean())  # moyenne de close brut x volume sur les 20 séances finissant à 100
