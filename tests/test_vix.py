"""Tests du VIX (D28). Données SYNTHÉTIQUES écrites à la main : aucun VIX réel n'a été téléchargé à ce stade."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ialab.backtest.scores import rankic_by_regime
from ialab.config import load_config
from ialab.features import vix as V

DATES = pd.bdate_range("2020-01-01", periods=400)


def _csv(values, dates=DATES, header="observation_date,VIXCLS") -> bytes:
    rows = [f"{d:%Y-%m-%d},{'.' if v is None else v}" for d, v in zip(dates, values)]
    return ("\n".join([header, *rows]) + "\n").encode()


def test_parse_reads_missing_days_and_refuses_unexpected_formats():
    s = V.parse_vix(_csv([15.0, None, 17.5]))
    assert s.index[0] == pd.Timestamp("2020-01-01") and s.iloc[0] == 15.0 and np.isnan(s.iloc[1]) and s.iloc[2] == 17.5
    for bad in (b"<html>erreur</html>", _csv([1.0], header="date,AUTRE"), _csv([-3.0]), _csv([10.0, 11.0], dates=[DATES[1], DATES[0]])):
        with pytest.raises(ValueError):
            V.parse_vix(bad)


def test_features_known_answer_and_no_forward_fill():
    # Série strictement croissante : le dernier point est toujours le plus haut de sa fenêtre -> percentile 1 ; dvix5 = log(v_t / v_{t-5}).
    v = pd.Series(np.arange(10.0, 10.0 + 300), index=DATES[:300])
    f = V.vix_features(v, pct_window=252, change_days=5)
    assert f["vix_pct252"].iloc[:251].isna().all() and (f["vix_pct252"].iloc[251:] == 1.0).all()
    assert f["dvix5"].iloc[10] == pytest.approx(np.log(v.iloc[10] / v.iloc[5])) and f["dvix5"].iloc[:5].isna().all()
    # Un jour sans VIX reste VIDE dans le jeu de variables (jamais reporté), et son voisin n'est pas contaminé.
    feats = pd.DataFrame({"date": DATES[:300].repeat(2), "ticker": ["A", "B"] * 300, "x": 0.5})
    v2 = v.copy(); v2.iloc[280] = np.nan
    out = V.add_vix(feats, V.vix_features(v2, 252, 5))
    day = out[out["date"] == DATES[280]]
    assert day["vix_pct252"].isna().all() and day["dvix5"].isna().all()
    assert out["vix_pct252"].dtype == np.float32 and (out["date"].to_numpy() == feats["date"].to_numpy()).all()


def test_features_never_read_the_future():
    # Couper le VIX après t ne change rien jusqu'à t.
    s = V.synthetic_vix(DATES, seed=3)
    full = V.vix_features(s, 252, 5)
    cut = V.vix_features(s.loc[:DATES[330]], 252, 5)
    pd.testing.assert_frame_equal(full.loc[:DATES[330]], cut)


def test_regimes_are_balanced_and_exclude_the_locked_period():
    s = V.synthetic_vix(DATES, seed=1)
    dev = DATES[:300]
    r = V.regime_labels(s, dev, 3)
    assert set(r) == {0, 1, 2} and r.index.max() <= dev[-1]  # pas de régime après la fin du développement
    assert r.value_counts().min() >= 95  # 300 jours, trois groupes à peu près égaux
    assert s[r[r == 0].index].max() <= s[r[r == 2].index].min()  # ordre des régimes = ordre du VIX


def test_rankic_by_regime_known_answer():
    # Régime bas : IC = +0,10 ; régime haut : IC = -0,10 (exact). Moyennes ±0,10, différence haut - bas = -0,20.
    idx = DATES[:200]
    regime = pd.Series(np.where(np.arange(200) % 2 == 0, 0, 1), index=idx)
    ic = pd.Series(np.where(regime == 0, 0.10, -0.10), index=idx)
    t = rankic_by_regime(ic, regime, lag=0)
    assert t.loc[0, "RankIC"] == pytest.approx(0.10) and t.loc[1, "RankIC"] == pytest.approx(-0.10)
    assert t.loc["haut - bas", "RankIC"] == pytest.approx(-0.20) and t.loc[0, "jours"] == 100
    # Même IC dans les deux régimes (bruit) : la différence est proche de zéro et son t petit.
    rng = np.random.default_rng(0)
    noise = pd.Series(rng.normal(0.01, 0.1, 2000), index=pd.bdate_range("2010-01-01", periods=2000))
    reg = pd.Series(rng.integers(0, 2, 2000), index=noise.index)
    assert abs(rankic_by_regime(noise, reg, lag=5).loc["haut - bas", "t NW"]) < 3


def test_download_validates_before_writing_and_never_overwrites(tmp_path):
    cfg = load_config()
    cfg = replace(cfg, vix=replace(cfg.vix, raw_dir=tmp_path / "vix"))
    out = V.download_vix(cfg, fetch=lambda url: _csv([15.0, 16.0, 17.0]))  # fetch simulé : aucun réseau
    meta = json.loads(out.with_suffix(".json").read_text())
    assert out.exists() and meta["rows"] == 3 and meta["series"] == "VIXCLS" and len(meta["sha256"]) == 64
    with pytest.raises(FileExistsError):
        V.download_vix(cfg, fetch=lambda url: _csv([15.0]))
    other = replace(cfg, vix=replace(cfg.vix, raw_dir=tmp_path / "autre"))
    with pytest.raises(ValueError):
        V.download_vix(other, fetch=lambda url: b"<html>429</html>")
    assert not list((tmp_path / "autre").glob("*.csv"))  # une réponse inattendue n'écrit rien
