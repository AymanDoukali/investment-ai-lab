"""Socle LightGBM, walk-forward (D17).

Un modèle par pli (D15) : entraînement sur le passé purgé, prédiction de l'année de test, aucune ligne sous clé.
Deux façons de fixer le nombre d'arbres :
- "fixed" : `n_estimators` du fichier de configuration, fixé avant d'avoir vu un IC (D3 option A) ;
- "early" : arrêt précoce sur la dernière année de l'entraînement (D3 option B), puis réentraînement sur tout
  l'entraînement avec ce nombre d'arbres.
Chaque pli est entraîné avec `n_seeds` graines ; on garde les prédictions de chaque graine et leur moyenne.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ialab.baselines.references import add_reference_scores, evaluate
from ialab.config import ModelConfig, ValidationConfig
from ialab.validation.splits import Split, development, exit_date


def lgb_params(mc: ModelConfig, seed: int, threads: int) -> dict:
    return {"objective": mc.objective, "num_leaves": mc.num_leaves, "learning_rate": mc.learning_rate,
            "min_child_samples": mc.min_child_samples, "feature_fraction": mc.feature_fraction,
            "bagging_fraction": mc.bagging_fraction, "bagging_freq": mc.bagging_freq, "seed": seed,
            "num_threads": threads, "verbose": -1, "force_row_wise": True, "deterministic": True}


@dataclass(frozen=True)
class InnerSplit:
    """Découpage de l'entraînement pour l'arrêt précoce : validation = dernières séances, séparée par la même purge."""
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp


def inner_split(calendar: pd.DatetimeIndex, train_end: pd.Timestamp, offset: int, n_valid: int) -> InnerSplit:
    i = calendar.get_loc(train_end)
    valid_start = calendar[i - n_valid + 1]
    inner_end = calendar[calendar.get_loc(valid_start) - offset]
    # La sortie de la dernière ligne d'entraînement interne tombe au plus tard le premier jour de validation (règle D15).
    if exit_date(calendar, inner_end, offset) > valid_start:
        raise AssertionError("purge interne violée")
    return InnerSplit(inner_end, valid_start, train_end)


def _best_trees(dsa: lgb.Dataset, dsv: lgb.Dataset, mc: ModelConfig, seed: int, threads: int) -> int:
    b = lgb.train(lgb_params(mc, seed, threads), dsa, num_boost_round=mc.max_trees_early, valid_sets=[dsv],
                  callbacks=[lgb.early_stopping(mc.early_stopping_rounds, verbose=False)])
    return max(int(b.best_iteration), 1)


def walk_forward(panel: pd.DataFrame, feats: pd.DataFrame, split: Split, calendar: pd.DatetimeIndex, mc: ModelConfig,
                 horizon: int, threads: int, tuning: str = "fixed", n_seeds: int | None = None,
                 n_estimators: int | None = None, on_model=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Renvoie (prédictions de test, informations par pli et graine, importances moyennes par pli).

    `feats` : mêmes lignes que `panel`, dans le même ordre (clés date, ticker), colonnes = variables.
    `n_seeds`, `n_estimators` : surcharges (fixture), sinon la configuration.
    `on_model(fold, seed, model, row)` : appelé après chaque modèle entraîné (suivi MLflow, D19).
    """
    if tuning not in ("fixed", "early"):
        raise ValueError(tuning)
    if not (panel["date"].to_numpy() == feats["date"].to_numpy()).all() or not (panel["ticker"].to_numpy() == feats["ticker"].to_numpy()).all():
        raise ValueError("panel et variables ne sont pas alignés ligne à ligne")
    names = [c for c in feats.columns if c not in ("date", "ticker")]
    dev_mask = (panel["date"] <= split.dev_end).to_numpy()  # la période sous clé n'est jamais lue
    dates = panel["date"].to_numpy()
    X = feats[names].to_numpy(np.float32)
    y = panel[f"target_{horizon}"].to_numpy(np.float64)
    usable = panel["has_price"].to_numpy()
    seeds = [mc.seed_base + k for k in range(n_seeds or mc.n_seeds)]
    n_fixed = n_estimators or mc.n_estimators
    preds, info, imps = [], [], []
    for f in split.folds:
        tr = dev_mask & (dates <= np.datetime64(f.train_end)) & ~np.isnan(y)
        te = dev_mask & (dates >= np.datetime64(f.test_start)) & (dates <= np.datetime64(f.test_end)) & usable
        if tr.sum() == 0 or te.sum() == 0:
            raise ValueError(f"Pli {f.name} : entraînement ou test vide")
        # Le découpage en classes (binning) ne dépend que des données : on construit les jeux une fois par pli, pas par graine.
        ds = lgb.Dataset(X[tr], y[tr], free_raw_data=False)
        Xte = X[te]
        if tuning == "early":
            sp = inner_split(calendar, f.train_end, split.offset, mc.inner_valid_sessions)
            a = tr & (dates <= np.datetime64(sp.train_end))
            v = tr & (dates >= np.datetime64(sp.valid_start))
            dsa = lgb.Dataset(X[a], y[a], free_raw_data=False)
            dsv = lgb.Dataset(X[v], y[v], reference=dsa, free_raw_data=False)
        out = pd.DataFrame({"date": panel["date"][te].to_numpy(), "ticker": panel["ticker"][te].to_numpy()})
        gain = np.zeros(len(names))
        for k, seed in enumerate(seeds):
            t0 = time.time()
            n_trees = n_fixed if tuning == "fixed" else _best_trees(dsa, dsv, mc, seed, threads)
            booster = lgb.train(lgb_params(mc, seed, threads), ds, num_boost_round=n_trees)
            out[f"pred_s{k}"] = booster.predict(Xte, num_threads=threads)
            g = booster.feature_importance("gain")
            gain += g / max(g.sum(), 1e-12)
            info.append({"pli": f.name, "graine": seed, "lignes entraînement": int(tr.sum()), "lignes test": int(te.sum()),
                         "arbres": n_trees, "secondes": round(time.time() - t0, 1), "dernière date d'entraînement": panel["date"][tr].max()})
            if on_model:
                on_model(fold=f, seed=seed, model=booster, row=info[-1])
        out["pred_mean"] = out[[f"pred_s{k}" for k in range(len(seeds))]].mean(axis=1)
        preds.append(out)
        imps.append(pd.DataFrame({"pli": f.name, "variable": names, "part du gain": gain / len(seeds)}))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(info), pd.concat(imps, ignore_index=True)


def run_cached(cache: Path | None, label: str, fn=None, track=None, resume: bool = False, **kw) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge `{cache}/{label}_*.parquet` s'il existe, sinon calcule `fn(**kw)` (par défaut `walk_forward`) et enregistre
    (cache=None : jamais enregistré). `track` (ialab.tracking.Tracking) : chaque modèle entraîné est conservé dans MLflow ;
    un résultat relu depuis le cache n'entraîne rien, donc ne conserve rien.
    `resume` : reprend la dernière série interrompue (modèles déjà conservés rechargés, non réentraînés ; `fn` doit accepter `reuse`)."""
    paths = [cache / f"{label}_{k}.parquet" for k in ("preds", "info", "imp")] if cache else None
    if paths and all(p.exists() for p in paths):
        return tuple(pd.read_parquet(p) for p in paths)  # type: ignore[return-value]
    fn = fn or walk_forward
    if track:
        with track.start(label, resume=resume) as run:
            res = fn(on_model=run.on_model, **({"reuse": run.reuse} if resume else {}), **kw)
            run.log_results(*res)
    else:
        res = fn(**kw)
    if paths:
        cache.mkdir(parents=True, exist_ok=True)
        for p, d in zip(paths, res):
            d.to_parquet(p, index=False)
    return res


def evaluate_runs(dev: pd.DataFrame, runs: dict[str, pd.DataFrame], split: Split, vc: ValidationConfig, horizon: int) -> pd.DataFrame:
    """Même tableau que les références (IC, RankIC, t Newey-West par pli) pour les références et chaque série de prédictions.

    Les scores des modèles s'appellent `{label}:mean` (moyenne des graines) et `{label}:s0`, `:s1`, ... (une graine).
    """
    df = add_reference_scores(development(dev, split))
    scores = ["score_momentum", "score_retournement"]
    for label, p in runs.items():
        cols = [c for c in p.columns if c.startswith("pred_")]
        ren = {c: f"{label}:{c[5:]}" for c in cols}
        df = df.merge(p[["date", "ticker", *cols]].rename(columns=ren), on=["date", "ticker"], how="left")
        scores += list(ren.values())
    return evaluate(df, split, vc, horizon, scores)


def fold_table(res: pd.DataFrame) -> pd.DataFrame:
    """RankIC moyen par pli (lignes) et par score (colonnes), avec la ligne « tous »."""
    r = res[res["méthode"] == "spearman"]
    return r.pivot(index="pli", columns="score", values="IC moyen").loc[list(dict.fromkeys(r["pli"]))]


def run_summary(res: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Une ligne par série de prédictions : RankIC moyen par graine (± écart-type entre graines), RankIC du score
    moyenné, ICIR, t de Newey-West, nombre de plis positifs et de plis meilleurs que la meilleure référence."""
    ft = fold_table(res)
    folds = ft.drop(index="tous")
    best_ref = folds[["score_momentum", "score_retournement"]].max(axis=1)
    tous = res[(res["pli"] == "tous")].set_index(["score", "méthode"])
    rows = []
    for lab in labels:
        seeds = [s for s in ft.columns if s.startswith(f"{lab}:s")]
        per_seed = ft.loc["tous", seeds]
        e = tous.loc[(f"{lab}:mean", "spearman")]
        rows.append({"série": lab, "RankIC par graine (moyenne)": per_seed.mean(), "écart-type entre graines": per_seed.std(ddof=1),
                     "RankIC du score moyenné": e["IC moyen"], "IC (Pearson) du score moyenné": tous.loc[(f"{lab}:mean", "pearson"), "IC moyen"],
                     "ICIR": e["ICIR"], "t Newey-West": e["t Newey-West"], "plis > 0": int((folds[f"{lab}:mean"] > 0).sum()),
                     "plis > meilleure référence": int((folds[f"{lab}:mean"] > best_ref).sum()), "plis": len(folds)})
    return pd.DataFrame(rows).set_index("série")


def _main() -> None:
    """`uv run python -m ialab.models.lgbm --threads 4 [--sets base3 prix12 alpha158] [--tunings fixed early]` (RUN RÉEL)."""
    import argparse

    from ialab.config import load_config, with_horizon
    from ialab.features.panel import build_full_panel
    from ialab.features.sets import SET_NAMES, features_path
    from ialab.tracking import Tracking
    from ialab.validation.splits import make_split

    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--sets", nargs="+", default=list(SET_NAMES))
    ap.add_argument("--tunings", nargs="+", default=["fixed", "early"])
    ap.add_argument("--folds", type=int, default=None, help="n'exécuter que les n premiers plis (mesure de durée)")
    ap.add_argument("--horizon", type=int, default=None, help="horizon de la cible en séances (défaut : la configuration) ; étiquette suffixée _h<horizon>")
    ap.add_argument("--no-mlflow", action="store_true", help="ne pas conserver les modèles (par défaut : chaque modèle est conservé dans MLflow)")
    a = ap.parse_args()
    cfg = load_config()
    if a.horizon:
        cfg = with_horizon(cfg, a.horizon)
    sfx = f"_h{a.horizon}" if a.horizon else ""
    panel, _, full = build_full_panel(cfg)
    split = make_split(full, panel["date"].min(), cfg.features, cfg.validation)
    if a.folds:
        split = Split(split.offset, split.folds[:a.folds], split.dev_end, split.lock_start)
    h = cfg.features.horizons[0]
    for s in a.sets:
        feats = pd.read_parquet(features_path(cfg, s))
        for t in a.tunings:
            t0 = time.time()
            label = f"{s}_{t}{sfx}" + (f"_{a.folds}plis" if a.folds else "")
            track = None if a.no_mlflow else Tracking(cfg, {"jeu": s, "reglage": t, "horizon": h, "origine": "ialab.models.lgbm"},
                                                      {"panel": cfg.features.panel_path, f"features_{s}": features_path(cfg, s)})
            _, info, _ = run_cached(cfg.model.oof_dir, label, track=track, panel=panel, feats=feats, split=split, calendar=full, mc=cfg.model,
                                    horizon=h, threads=a.threads, tuning=t)
            print(label, f"{time.time() - t0:.0f} s", "arbres moyens :", round(info["arbres"].mean()))


if __name__ == "__main__":
    _main()
