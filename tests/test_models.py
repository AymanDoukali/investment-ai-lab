"""Tests du socle LightGBM walk-forward. Données SYNTHÉTIQUES (signal planté), jamais utilisées pour un résultat."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ialab.config import FeaturesConfig, ModelConfig, ValidationConfig
from ialab.models.lgbm import evaluate_runs, inner_split, walk_forward
from ialab.validation.splits import exit_date, make_split

FC = FeaturesConfig(horizons=[5], entry_lag=1, momentum_window=252, momentum_skip=21, reversal_window=5,
                    vol_window=20, panel_path=Path("unused"))
VC = ValidationConfig(lock_start="2022-10-24", first_test_year=2021, min_stocks_per_day=5, nw_lag=5)
MC = ModelConfig("regression", 8, 0.1, 20, 50, 1.0, 0.7, 1, 2, 7, 100, 10, 120, Path("unused"), Path("unused"))
CAL = pd.bdate_range("2019-01-01", "2023-03-31")
SPLIT = make_split(CAL, "2019-06-03", FC, VC)


def _data(signal=True, seed=0):
    rng = np.random.default_rng(seed)
    dates = CAL[CAL >= "2019-06-03"]
    n = 20
    d = np.repeat(dates, n)
    t = np.tile([f"T{i}" for i in range(n)], len(dates))
    x1 = rng.random(len(d))
    ret = (x1 - 0.5 if signal else 0) + rng.normal(0, 0.5, len(d))  # rendement = signal + bruit
    panel = pd.DataFrame({"date": d, "ticker": t, "has_price": True, "fwd_ret_5": ret,
                          "mom_rank": rng.random(len(d)), "rev_rank": rng.random(len(d))})
    panel["target_5"] = panel.groupby("date")["fwd_ret_5"].rank(pct=True)
    feats = pd.DataFrame({"date": d, "ticker": t, "x1": x1, "x2": rng.random(len(d))})
    # lignes sous clé : cible piégée. Si le modèle les lisait, on le verrait dans les dates de prédiction ou d'entraînement.
    lock = panel["date"] >= SPLIT.lock_start
    panel.loc[lock, "target_5"] = 99.0
    return panel, feats


def test_signal_is_recovered_and_lock_is_never_used():
    panel, feats = _data(True)
    preds, info, imp = walk_forward(panel, feats, SPLIT, CAL, MC, 5, threads=2)
    assert preds["date"].max() <= SPLIT.dev_end  # aucune prédiction sur la période sous clé
    for f in SPLIT.folds:
        last = info.loc[info["pli"] == f.name, "dernière date d'entraînement"].max()
        assert last <= f.train_end  # l'entraînement s'arrête avant la purge
        assert exit_date(CAL, last, SPLIT.offset) <= f.test_start  # et sa cible ne déborde pas sur le test
    assert imp.groupby("pli")["part du gain"].sum().round(6).eq(1).all()
    assert imp[imp["variable"] == "x1"]["part du gain"].mean() > 0.8  # le modèle s'appuie sur la variable porteuse
    r = evaluate_runs(panel, {"m": preds}, SPLIT, VC, 5)
    ic = r[(r["pli"] == "tous") & (r["méthode"] == "spearman") & (r["score"] == "m:mean")]["IC moyen"].iloc[0]
    assert ic > 0.2


def test_pure_noise_has_no_ic():
    panel, feats = _data(False, seed=3)
    preds, _, _ = walk_forward(panel, feats, SPLIT, CAL, MC, 5, threads=2)
    r = evaluate_runs(panel, {"m": preds}, SPLIT, VC, 5)
    ic = r[(r["pli"] == "tous") & (r["méthode"] == "spearman") & (r["score"] == "m:mean")]["IC moyen"].iloc[0]
    assert abs(ic) < 0.03


def test_same_seed_same_predictions():
    panel, feats = _data(True)
    a, _, _ = walk_forward(panel, feats, SPLIT, CAL, MC, 5, threads=2)
    b, _, _ = walk_forward(panel, feats, SPLIT, CAL, MC, 5, threads=2)
    assert a["pred_mean"].equals(b["pred_mean"])
    assert not a["pred_s0"].equals(a["pred_s1"])  # deux graines donnent bien deux modèles différents (sous-échantillon de lignes différent)


def test_early_stopping_uses_an_inner_purge_and_fixed_ignores_validation():
    for f in SPLIT.folds:
        sp = inner_split(CAL, f.train_end, SPLIT.offset, MC.inner_valid_sessions)
        assert exit_date(CAL, sp.train_end, SPLIT.offset) <= sp.valid_start and sp.valid_end == f.train_end
    panel, feats = _data(True)
    _, info, _ = walk_forward(panel, feats, SPLIT, CAL, MC, 5, threads=2, tuning="early")
    assert info["arbres"].between(1, MC.max_trees_early).all()
    # le réentraînement final voit TOUT l'entraînement (pas seulement la partie interne)
    _, info_f, _ = walk_forward(panel, feats, SPLIT, CAL, MC, 5, threads=2, tuning="fixed")
    assert (info["lignes entraînement"].to_numpy() == info_f["lignes entraînement"].to_numpy()).all()


def test_misaligned_features_are_refused():
    panel, feats = _data(True)
    with pytest.raises(ValueError):
        walk_forward(panel, feats.sample(frac=1.0, random_state=1).reset_index(drop=True), SPLIT, CAL, MC, 5, threads=2)
    with pytest.raises(ValueError):
        walk_forward(panel, feats, SPLIT, CAL, MC, 5, threads=2, tuning="grille")
