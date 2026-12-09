"""Tests des variantes du socle. Données SYNTHÉTIQUES (signal planté), jamais utilisées pour un résultat."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ialab.config import FeaturesConfig, ModelConfig, ValidationConfig, ZooConfig
from ialab.models.lgbm import evaluate_runs
from ialab.models.zoo import MODELS, ensemble, paired_table, rank_labels, walk_forward
from ialab.validation.splits import exit_date, make_split

FC = FeaturesConfig(horizons=[5], entry_lag=1, momentum_window=252, momentum_skip=21, reversal_window=5,
                    vol_window=20, panel_path=Path("unused"))
VC = ValidationConfig(lock_start="2022-10-24", first_test_year=2021, min_stocks_per_day=5, nw_lag=5)
MC = ModelConfig("regression", 8, 0.1, 20, 50, 1.0, 0.7, 1, 2, 7, 100, 10, 120, Path("unused"), Path("unused"))
ZC = ZooConfig(0.5, 2, 1.0, 10, 50, 1.0, 20, 4, 0.1, 5, 100, 20, [8], 0.01, 512, 40)
CAL = pd.bdate_range("2019-01-01", "2023-03-31")
SPLIT = make_split(CAL, "2019-06-03", FC, VC)


def _data(signal=True, seed=0, nan_share=0.0):
    rng = np.random.default_rng(seed)
    dates = CAL[CAL >= "2019-06-03"]
    n = 20
    d, t = np.repeat(dates, n), np.tile([f"T{i}" for i in range(n)], len(dates))
    x1 = rng.random(len(d))
    ret = (x1 - 0.5 if signal else 0) + rng.normal(0, 0.5, len(d))
    panel = pd.DataFrame({"date": d, "ticker": t, "has_price": True, "fwd_ret_5": ret, "mom_rank": rng.random(len(d)), "rev_rank": rng.random(len(d))})
    panel["target_5"] = panel.groupby("date")["fwd_ret_5"].rank(pct=True)
    x2 = np.where(rng.random(len(d)) < nan_share, np.nan, rng.random(len(d)))
    feats = pd.DataFrame({"date": d, "ticker": t, "x1": x1, "x2": x2})
    panel.loc[panel["date"] >= SPLIT.lock_start, "target_5"] = 99.0  # cible piégée sous clé : si lue, on le verrait
    return panel, feats


def _ic(panel, preds, label="m"):
    r = evaluate_runs(panel, {label: preds}, SPLIT, VC, 5)
    return r[(r["pli"] == "tous") & (r["méthode"] == "spearman") & (r["score"] == f"{label}:mean")]["IC moyen"].iloc[0]


@pytest.mark.parametrize("model", MODELS)
def test_each_model_recovers_a_planted_signal_and_never_reads_the_lock(model):
    panel, feats = _data(True, nan_share=0.05)
    preds, info, _ = walk_forward(model, panel, feats, SPLIT, CAL, MC, ZC, 5, threads=2)
    assert preds["date"].max() <= SPLIT.dev_end and not preds["pred_mean"].isna().any()  # vides gérés, rien sous clé
    for f in SPLIT.folds:
        last = info.loc[info["pli"] == f.name, "dernière date d'entraînement"].max()
        assert exit_date(CAL, last, SPLIT.offset) <= f.test_start  # même purge que D15
    assert _ic(panel, preds) > 0.15  # le signal planté (x1) est retrouvé


@pytest.mark.parametrize("model", MODELS)
def test_each_model_finds_nothing_in_pure_noise(model):
    panel, feats = _data(False, seed=3)
    preds, _, _ = walk_forward(model, panel, feats, SPLIT, CAL, MC, ZC, 5, threads=2)
    assert abs(_ic(panel, preds)) < 0.04


def test_ridge_uses_one_seed_others_use_n_seeds():
    panel, feats = _data(True)
    p, i, _ = walk_forward("ridge", panel, feats, SPLIT, CAL, MC, ZC, 5, threads=2)
    assert [c for c in p.columns if c.startswith("pred_s")] == ["pred_s0"]
    q, _, _ = walk_forward("extratrees", panel, feats, SPLIT, CAL, MC, ZC, 5, threads=2)
    assert [c for c in q.columns if c.startswith("pred_s")] == ["pred_s0", "pred_s1"]


def test_rank_labels_are_integer_quintiles_of_the_day():
    t = np.array([0.05, 0.2, 0.2000001, 0.45, 0.6, 0.8, 1.0])
    assert rank_labels(t, 5).tolist() == [0, 0, 1, 2, 2, 3, 4]  # (0, 0.2] -> 0 ... (0.8, 1] -> 4


def test_unsorted_panel_and_misaligned_features_are_refused():
    panel, feats = _data(True)
    with pytest.raises(ValueError):  # des groupes de LambdaRank faux : un jour coupé en morceaux
        walk_forward("lambdarank", panel.sample(frac=1.0, random_state=0).reset_index(drop=True), feats, SPLIT, CAL, MC, ZC, 5, threads=2)
    with pytest.raises(ValueError):
        walk_forward("ridge", panel, feats.sample(frac=1.0, random_state=1).reset_index(drop=True), SPLIT, CAL, MC, ZC, 5, threads=2)
    with pytest.raises(ValueError):
        walk_forward("inconnu", panel, feats, SPLIT, CAL, MC, ZC, 5, threads=2)


def test_ensemble_averages_day_ranks_not_raw_scores():
    d = pd.to_datetime(["2020-01-02"] * 3)
    a = pd.DataFrame({"date": d, "ticker": list("XYZ"), "pred_mean": [0.1, 0.2, 0.3]})
    b = pd.DataFrame({"date": d, "ticker": list("XYZ"), "pred_mean": [300.0, 100.0, 200.0]})  # autre échelle
    e = ensemble({"a": a, "b": b}).set_index("ticker")["pred_mean"]
    # rangs a : 1/3, 2/3, 1 ; rangs b : 1, 1/3, 2/3 ; moyenne : 2/3, 1/2, 5/6
    assert e.to_dict() == pytest.approx({"X": 2 / 3, "Y": 1 / 2, "Z": 5 / 6})


def test_paired_table_known_answer():
    panel, feats = _data(True)
    preds, _, _ = walk_forward("ridge", panel, feats, SPLIT, CAL, MC, ZC, 5, threads=2)
    from ialab.baselines.references import add_reference_scores
    dev = add_reference_scores(panel[panel["date"] <= SPLIT.dev_end])
    t = paired_table(dev, {"ridge": preds}, VC, SPLIT, 5, {"momentum": "score_momentum"})
    assert t.loc["ridge", "écart vs momentum"] > 0.1 and t.loc["ridge", "t vs momentum"] > 5  # signal planté contre un score aléatoire


def test_with_horizon_extends_the_purge_without_touching_the_default_config():
    from ialab.config import load_config, with_horizon
    base, h20 = load_config(), with_horizon(load_config(), 20)
    assert base.features.horizons == [5] and h20.features.horizons == [20]  # la configuration par défaut ne bouge pas
    assert make_split(CAL, "2019-06-03", base.features, VC).offset == 6 and make_split(CAL, "2019-06-03", h20.features, VC).offset == 21  # D15 : entry_lag + horizon
    s5, s20 = SPLIT, make_split(CAL, "2019-06-03", h20.features, VC)
    assert s20.lock_start == s5.lock_start and s20.dev_end < s5.dev_end  # même clé, mais les derniers jours de dev retirés : la sortie à 21 séances reste avant la clé
    assert exit_date(CAL, s20.dev_end, s20.offset) <= s20.lock_start
