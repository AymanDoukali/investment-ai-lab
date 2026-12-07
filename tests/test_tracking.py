"""Tests de la persistance MLflow : chaque modèle est conservé et, rechargé, redonne les mêmes prédictions.
Données SYNTHÉTIQUES (voir test_zoo.py), magasin MLflow dans un dossier temporaire."""
from dataclasses import replace

import mlflow
import numpy as np
import pytest

from ialab.config import load_config
from ialab.models.lgbm import run_cached, walk_forward as lgbm_walk_forward
from ialab.models.zoo import MODELS, NEEDS_FILLED, walk_forward
from ialab.tracking import Tracking
from test_models import MC as LMC, _data as _ldata
from test_zoo import CAL, MC, SPLIT, ZC, _data

CFG = load_config()


@pytest.fixture(scope="module")
def track(tmp_path_factory):
    return Tracking(CFG, params={"jeu": "synthetique"}, root=tmp_path_factory.mktemp("mlflow"))  # une seule base : sa création est lente


def _runs(track, label, role):
    return mlflow.search_runs([track.exp_id], filter_string=f"tags.`ialab.label` = '{label}' and tags.`ialab.role` = '{role}'", output_format="list")


def _reload(uri, family):
    return {"catboost": mlflow.catboost, "lightgbm": mlflow.lightgbm}.get(family, mlflow.sklearn).load_model(uri)


@pytest.mark.parametrize("model", MODELS)
def test_every_trained_model_is_persisted_and_reproduces_its_predictions(model, track):
    panel, feats = _data(True, nan_share=0.05)
    preds, info, imp = run_cached(None, f"zoo_{model}", fn=walk_forward, track=track, model=model, panel=panel, feats=feats,
                                  split=SPLIT, calendar=CAL, mc=MC, zc=ZC, horizon=5, threads=2)
    kids = _runs(track, f"zoo_{model}", "model")
    assert len(kids) == len(info) == len(SPLIT.folds) * (1 if model == "ridge" else ZC.n_seeds)  # AUCUN modèle perdu
    parents = _runs(track, f"zoo_{model}", "parent")
    assert len(parents) == 1 and parents[0].data.params["jeu"] == "synthetique" and "git.commit" in parents[0].data.params
    # Un modèle rechargé (premier pli, première graine) redonne les prédictions enregistrées.
    f = SPLIT.folds[0]
    k = next(r for r in kids if r.data.tags["ialab.fold"] == f.name and r.data.tags["ialab.seed"] == str(MC.seed_base))
    X = feats[["x1", "x2"]].to_numpy(np.float32)
    if model in NEEDS_FILLED:
        X = np.where(np.isnan(X), np.float32(ZC.neutral_rank), X)
    te = ((panel["date"] >= f.test_start) & (panel["date"] <= f.test_end)).to_numpy()
    back = _reload(f"runs:/{k.info.run_id}/model", {"catboost": "catboost", "lambdarank": "lightgbm"}.get(model, "sklearn"))
    got = back.predict(X[te])
    ref = preds[(preds["date"] >= f.test_start) & (preds["date"] <= f.test_end)].sort_values(["date", "ticker"])
    key = panel[te].assign(p=got).sort_values(["date", "ticker"])
    assert np.allclose(key["p"].to_numpy(), ref["pred_s0"].to_numpy(), atol=1e-6)


def test_lightgbm_baseline_is_persisted_too_and_cache_hit_trains_nothing(tmp_path, track):
    panel, feats = _ldata(True)
    cache = tmp_path / "oof"
    kw = dict(panel=panel, feats=feats, split=SPLIT, calendar=CAL, mc=LMC, horizon=5, threads=2, tuning="fixed")
    _, info, _ = run_cached(cache, "lgbm", track=track, **kw)
    n = len(_runs(track, "lgbm", "model"))
    assert n == len(info) == len(SPLIT.folds) * LMC.n_seeds
    run_cached(cache, "lgbm", track=track, **kw)  # relu depuis le cache : rien de nouveau n'est entraîné ni consigné
    assert len(_runs(track, "lgbm", "model")) == n and len(_runs(track, "lgbm", "parent")) == 1


def test_log_summary_reports_series_without_a_run(track):
    import pandas as pd
    panel, feats = _data(True)
    run_cached(None, "sum_ridge", fn=walk_forward, track=track, model="ridge", panel=panel, feats=feats, split=SPLIT, calendar=CAL,
               mc=MC, zc=ZC, horizon=5, threads=2)
    summ = pd.DataFrame({"RankIC du score moyenné": [0.01, 0.02], "ICIR": [0.1, 0.2]}, index=["ridge", "ensemble"])
    assert track.log_summary(summ, mapping={"ridge": "sum_ridge"}) == ["ensemble"]  # l'ensemble n'est pas un modèle entraîné
    parent = _runs(track, "sum_ridge", "parent")[0]
    assert mlflow.MlflowClient().get_run(parent.info.run_id).data.metrics["rankic_score_moyenne"] == pytest.approx(0.01)


def test_resume_reloads_persisted_models_and_trains_only_the_missing_ones(track, monkeypatch):
    import ialab.models.zoo as zoo
    panel, feats = _data(True, nan_share=0.05)
    kw = dict(model="lambdarank", panel=panel, feats=feats, split=SPLIT, calendar=CAL, mc=MC, zc=ZC, horizon=5, threads=2)
    ref, ref_info, _ = walk_forward(**kw)  # série jamais interrompue : la référence
    total = len(ref_info)

    def crashing(on_model, **k):  # simule une interruption après 3 modèles conservés
        n = []
        def hook(**m):
            on_model(**m)
            n.append(1)
            if len(n) == 3:
                raise RuntimeError("interruption")
        return walk_forward(on_model=hook, **k)
    with pytest.raises(RuntimeError):
        run_cached(None, "resume_lr", fn=crashing, track=track, **kw)
    assert len(_runs(track, "resume_lr", "model")) == 3

    fits = []
    real = zoo.fit_predict
    monkeypatch.setattr(zoo, "fit_predict", lambda *a, **k: fits.append(1) or real(*a, **k))
    preds, info, _ = run_cached(None, "resume_lr", fn=walk_forward, track=track, resume=True, **kw)
    assert len(fits) == total - 3  # les 3 modèles déjà conservés ne sont PAS réentraînés
    assert len(_runs(track, "resume_lr", "model")) == total and len(_runs(track, "resume_lr", "parent")) == 1  # pas de doublon
    assert np.allclose(preds.sort_values(["date", "ticker"])["pred_mean"].to_numpy(), ref.sort_values(["date", "ticker"])["pred_mean"].to_numpy(), atol=1e-6)
    assert (info["secondes"] >= 0).all() and list(info["graine"]) == list(ref_info["graine"])

