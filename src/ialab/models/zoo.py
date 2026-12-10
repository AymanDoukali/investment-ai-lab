"""Variantes du socle sur prix12 (D18) : ridge, ExtraTrees, CatBoost, LightGBM LambdaRank, MLP, et leur ensemble.

Mêmes plis, mêmes variables et même cible que le socle LightGBM (`lgbm.py`) : seul le modèle change. Hyperparamètres
fixés d'avance dans `config/default.toml [zoo]`. Chaque modèle est un « ajusteur » : (entraînement, test, graine) -> prédictions.
"""
from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ialab.config import ModelConfig, ValidationConfig, ZooConfig
from ialab.models.lgbm import lgb_params
from ialab.validation.metrics import daily_ic, newey_west_t
from ialab.validation.splits import Split

MODELS = ("ridge", "extratrees", "catboost", "lambdarank", "mlp")
NEEDS_FILLED = {"ridge", "extratrees", "mlp"}  # n'acceptent pas les rangs manquants (CatBoost et LightGBM, si)


def rank_labels(target: np.ndarray, levels: int) -> np.ndarray:
    """Quintiles (par défaut) du jour : rang du jour dans (0, 1] -> étiquette entière 0..levels-1 (LambdaRank veut des entiers)."""
    return np.clip(np.ceil(target * levels).astype(int) - 1, 0, levels - 1)


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.abs(np.asarray(x, dtype=float))
    return x / max(x.sum(), 1e-12)


def _score(model: str, m, Xte, zc: ZooConfig, threads: int):
    """(prédictions de test, importance normalisée ou None, nombre d'arbres ou None) d'un modèle DÉJÀ ajusté.
    Séparé de l'ajustement pour pouvoir rejouer un modèle rechargé depuis MLflow (reprise d'un entraînement interrompu)."""
    if model == "ridge":
        return m.predict(Xte), _norm(m.coef_), None
    if model == "extratrees":
        return m.predict(Xte), _norm(m.feature_importances_), zc.et_n_estimators
    if model == "catboost":
        return m.predict(Xte), _norm(m.get_feature_importance()), zc.cb_iterations
    if model == "lambdarank":
        return m.predict(Xte, num_threads=threads), _norm(m.feature_importance("gain")), zc.rank_n_estimators
    return m.predict(Xte), None, None  # mlp : ni arbres ni importance


def fit_predict(model: str, Xtr, ytr, dtr, Xte, zc: ZooConfig, mc: ModelConfig, seed: int, threads: int):
    """(prédictions de test, importance normalisée ou None, nombre d'arbres ou None, modèle ajusté)."""
    if model == "ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=zc.ridge_alpha).fit(Xtr, ytr)
    elif model == "extratrees":
        from sklearn.ensemble import ExtraTreesRegressor
        m = ExtraTreesRegressor(n_estimators=zc.et_n_estimators, min_samples_leaf=zc.et_min_samples_leaf,
                                max_features=zc.et_max_features, n_jobs=threads, random_state=seed).fit(Xtr, ytr)
    elif model == "catboost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(iterations=zc.cb_iterations, depth=zc.cb_depth, learning_rate=zc.cb_learning_rate, loss_function="RMSE",
                              random_seed=seed, thread_count=threads, verbose=0, allow_writing_files=False).fit(Xtr, ytr)
    elif model == "lambdarank":
        # Les lignes sont triées par date : un groupe = un jour (le classement se juge à l'intérieur d'un jour).
        _, groups = np.unique(dtr, return_counts=True)
        params = lgb_params(mc, seed, threads) | {"objective": "lambdarank", "lambdarank_truncation_level": zc.rank_truncation,
                                                   "label_gain": list(range(zc.rank_levels))}
        m = lgb.train(params, lgb.Dataset(Xtr, rank_labels(ytr, zc.rank_levels), group=groups), num_boost_round=zc.rank_n_estimators)
    elif model == "mlp":
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.neural_network import MLPRegressor
        m = MLPRegressor(hidden_layer_sizes=tuple(zc.mlp_hidden), activation="relu", solver="adam", learning_rate_init=zc.mlp_learning_rate,
                         batch_size=zc.mlp_batch_size, max_iter=zc.mlp_epochs, early_stopping=False, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # 15 époques fixées d'avance : l'arrêt avant convergence est voulu
            m.fit(Xtr, ytr)
    else:
        raise ValueError(f"Modèle inconnu : {model} (attendu : {MODELS})")
    return (*_score(model, m, Xte, zc, threads), m)


def walk_forward(model: str, panel: pd.DataFrame, feats: pd.DataFrame, split: Split, calendar: pd.DatetimeIndex, mc: ModelConfig,
                 zc: ZooConfig, horizon: int, threads: int, n_seeds: int | None = None, on_model=None, reuse=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Même contrat que `lgbm.walk_forward` : (prédictions de test, informations par pli et graine, importances par pli).

    Un modèle par pli (D15), entraîné sur le passé purgé ; rien de la période sous clé n'est lu.
    Le ridge est déterministe : une seule graine. `on_model(fold, seed, model, row)` : suivi MLflow (D19).
    `reuse(fold, seed)` : (modèle déjà entraîné, secondes d'origine) ou None ; sert à reprendre une exécution interrompue sans réentraîner.
    """
    if not (panel["date"].to_numpy() == feats["date"].to_numpy()).all() or not (panel["ticker"].to_numpy() == feats["ticker"].to_numpy()).all():
        raise ValueError("panel et variables ne sont pas alignés ligne à ligne")
    dates = panel["date"].to_numpy()
    if (np.diff(dates.astype("int64")) < 0).any():
        raise ValueError("Le panel doit être trié par date (les groupes de LambdaRank sont des jours)")
    names = [c for c in feats.columns if c not in ("date", "ticker")]
    X = feats[names].to_numpy(np.float32)
    if model in NEEDS_FILLED:
        X = np.where(np.isnan(X), np.float32(zc.neutral_rank), X)  # rang médian = neutre
    y = panel[f"target_{horizon}"].to_numpy(np.float64)
    dev = (panel["date"] <= split.dev_end).to_numpy()  # la période sous clé n'est jamais lue
    usable = panel["has_price"].to_numpy()
    seeds = [mc.seed_base + k for k in range(1 if model == "ridge" else (n_seeds or zc.n_seeds))]
    preds, info, imps = [], [], []
    for f in split.folds:
        tr = dev & (dates <= np.datetime64(f.train_end)) & ~np.isnan(y)
        te = dev & (dates >= np.datetime64(f.test_start)) & (dates <= np.datetime64(f.test_end)) & usable
        if tr.sum() == 0 or te.sum() == 0:
            raise ValueError(f"Pli {f.name} : entraînement ou test vide")
        Xtr, ytr, dtr, Xte = X[tr], y[tr], dates[tr], X[te]
        out = pd.DataFrame({"date": panel["date"][te].to_numpy(), "ticker": panel["ticker"][te].to_numpy()})
        imp = np.zeros(len(names))
        for k, seed in enumerate(seeds):
            t0, kept = time.time(), reuse(f, seed) if reuse else None
            if kept:
                fitted, secs = kept
                p, g, n_trees = _score(model, fitted, Xte, zc, threads)
            else:
                with threadpool_limits(limits=threads):
                    p, g, n_trees, fitted = fit_predict(model, Xtr, ytr, dtr, Xte, zc, mc, seed, threads)
                secs = round(time.time() - t0, 1)
            out[f"pred_s{k}"] = p
            imp += g if g is not None else np.nan
            info.append({"pli": f.name, "graine": seed, "lignes entraînement": int(tr.sum()), "lignes test": int(te.sum()),
                         "arbres": n_trees if n_trees is not None else np.nan, "secondes": secs,
                         "dernière date d'entraînement": panel["date"][tr].max()})
            if on_model and not kept:  # un modèle repris est déjà conservé
                on_model(fold=f, seed=seed, model=fitted, row=info[-1])
        out["pred_mean"] = out[[f"pred_s{k}" for k in range(len(seeds))]].mean(axis=1)
        preds.append(out)
        imps.append(pd.DataFrame({"pli": f.name, "variable": names, "part du gain": imp / len(seeds)}))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(info), pd.concat(imps, ignore_index=True)


def day_ranks(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rang du jour (0 à 1) de la prédiction moyennée de chaque modèle : colonnes date, ticker, r0, r1, ... (titres notés par tous)."""
    out = None
    for k, (name, p) in enumerate(runs.items()):
        r = p[["date", "ticker", "pred_mean"]].copy()
        r[f"r{k}"] = r.groupby("date")["pred_mean"].rank(pct=True)
        r = r.drop(columns="pred_mean")
        out = r if out is None else out.merge(r, on=["date", "ticker"], how="inner")
    return out


def ensemble(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Moyenne égale (choisie d'avance) des rangs du jour des prédictions moyennées de chaque modèle.

    Les échelles des modèles diffèrent (rang prédit, score de classement) : on les rend comparables par le rang du jour.
    """
    out = day_ranks(runs)
    out["pred_mean"] = out[[c for c in out.columns if c.startswith("r") and c[1:].isdigit()]].mean(axis=1)
    out["pred_s0"] = out["pred_mean"]  # une seule « graine » : pour que les tableaux du notebook 07 s'appliquent tels quels
    return out[["date", "ticker", "pred_s0", "pred_mean"]]


def paired_table(dev: pd.DataFrame, runs: dict[str, pd.DataFrame], vc: ValidationConfig, split: Split, horizon: int,
                 refs: dict[str, str]) -> pd.DataFrame:
    """Différence de RankIC quotidien (modèle - référence) et son t de Newey-West, pour chaque modèle et chaque référence.

    `refs` : nom -> colonne de `dev` (ex. "score_retournement") ou clé de `runs`. Seuls les jours de test servent (D15).
    """
    df = dev[(dev["date"] >= pd.Timestamp(split.folds[0].test_start)) & (dev["date"] <= split.dev_end)]
    cols = {}
    for name, p in runs.items():
        df = df.merge(p[["date", "ticker", "pred_mean"]].rename(columns={"pred_mean": name}), on=["date", "ticker"], how="left")
        cols[name] = name
    ic = {n: daily_ic(df, c, f"fwd_ret_{horizon}", "spearman", vc.min_stocks_per_day) for n, c in {**cols, **{r: c for r, c in refs.items() if r not in cols}}.items()}
    rows = []
    for name in runs:
        row = {"modèle": name, "RankIC": ic[name].mean()}
        for r in refs:
            if r == name:
                continue
            d = (ic[name] - ic[r]).dropna()
            row[f"écart vs {r}"], row[f"t vs {r}"] = d.mean(), newey_west_t(d, vc.nw_lag)
        rows.append(row)
    return pd.DataFrame(rows).set_index("modèle")


def _main() -> None:
    """`uv run python -m ialab.models.zoo --threads 4 [--models ridge extratrees ...] [--resume]` (RUN RÉEL, calcul local)."""
    import argparse

    from ialab.config import load_config, with_horizon
    from ialab.features.panel import build_full_panel
    from ialab.features.sets import features_path
    from ialab.models.lgbm import run_cached
    from ialab.tracking import Tracking
    from ialab.validation.splits import make_split

    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--horizon", type=int, default=None, help="horizon de la cible en séances (défaut : la configuration) ; étiquette suffixée _h<horizon>")
    ap.add_argument("--features", default="prix12", help="jeu de variables (défaut prix12) ; un autre jeu suffixe l'étiquette : zoo_<modèle>_<jeu>")
    ap.add_argument("--resume", action="store_true", help="reprendre une série interrompue : les modèles déjà conservés dans MLflow ne sont pas réentraînés")
    ap.add_argument("--no-mlflow", action="store_true", help="ne pas conserver les modèles (par défaut : chaque modèle est conservé dans MLflow)")
    a = ap.parse_args()
    cfg = load_config()
    if a.horizon:
        cfg = with_horizon(cfg, a.horizon)
    sfx = f"_h{a.horizon}" if a.horizon else ""
    panel, _, full = build_full_panel(cfg)
    split = make_split(full, panel["date"].min(), cfg.features, cfg.validation)
    feats = pd.read_parquet(features_path(cfg, a.features))
    tag = "" if a.features == "prix12" else f"_{a.features}"
    for m in a.models:
        t0 = time.time()
        track = None if a.no_mlflow else Tracking(cfg, {"famille": m, "jeu": a.features, "horizon": cfg.features.horizons[0], "origine": "ialab.models.zoo"},
                                                  {"panel": cfg.features.panel_path, f"features_{a.features}": features_path(cfg, a.features)})
        _, info, _ = run_cached(cfg.model.oof_dir, f"zoo_{m}{tag}{sfx}", fn=walk_forward, track=track, model=m, panel=panel, feats=feats, split=split,
                                calendar=full, mc=cfg.model, zc=cfg.zoo, horizon=cfg.features.horizons[0], threads=a.threads, resume=a.resume)
        print(m, f"{time.time() - t0:.0f} s", "modèles :", len(info))


if __name__ == "__main__":
    _main()
