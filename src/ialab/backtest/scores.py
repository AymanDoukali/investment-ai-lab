"""Scores à backtester (D20) : références naïves et prédictions déjà calculées (jamais de réentraînement ici)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ialab.baselines.references import SIGNALS, add_reference_scores
import numpy as np

from ialab.models.zoo import MODELS, day_ranks, ensemble
from ialab.validation.metrics import daily_ic, newey_west_t

LIGHTGBM = ["base3_fixed", "base3_early", "prix12_fixed", "prix12_early", "alpha158_fixed", "alpha158_early"]  # D17
ENSEMBLE_OF = [*(f"zoo_{m}" for m in MODELS), "prix12_fixed"]  # D18 : 5 modèles + LightGBM prix12 en arbres fixes


def reference_scores(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Momentum et retournement (signes fixés d'avance, D16) sur les lignes qui ont un prix et un score."""
    p = add_reference_scores(panel)
    return {n: p.loc[p["has_price"], ["date", "ticker", f"score_{n}"]].rename(columns={f"score_{n}": "score"}).dropna() for n in SIGNALS}


def model_scores(oof_dir: Path) -> dict[str, pd.DataFrame]:
    """Prédictions moyennées sur les graines des 6 séries LightGBM, des 5 variantes et de leur ensemble.
    Lève une erreur si un fichier manque : une série absente ne doit jamais disparaître en silence."""
    labels = [*LIGHTGBM, *(f"zoo_{m}" for m in MODELS)]
    missing = [lab for lab in labels if not (oof_dir / f"{lab}_preds.parquet").exists()]
    if missing:
        raise FileNotFoundError(f"Prédictions absentes de {oof_dir} : {missing}")
    runs = {lab: pd.read_parquet(oof_dir / f"{lab}_preds.parquet") for lab in labels}
    runs["ensemble"] = ensemble({k: runs[k] for k in ENSEMBLE_OF})
    return {lab.removeprefix("zoo_"): p[["date", "ticker", "pred_mean"]].rename(columns={"pred_mean": "score"}) for lab, p in runs.items()}


def ensemble_members(oof_dir: Path) -> dict[str, pd.DataFrame]:
    """Les 6 séries dont l'ensemble est la moyenne (D18). Erreur si un fichier manque."""
    missing = [lab for lab in ENSEMBLE_OF if not (oof_dir / f"{lab}_preds.parquet").exists()]
    if missing:
        raise FileNotFoundError(f"Prédictions absentes de {oof_dir} : {missing}")
    return {lab: pd.read_parquet(oof_dir / f"{lab}_preds.parquet") for lab in ENSEMBLE_OF}


def agreement(members: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Par (date, ticker) : moyenne des rangs du jour des modèles (= score de l'ensemble) et écart-type de ces rangs (désaccord).

    Écart-type de la population (ddof = 0) : le nombre de modèles est fixe (6), on ne cherche pas à estimer une variance plus large.
    """
    r = day_ranks(members)
    cols = [c for c in r.columns if c.startswith("r") and c[1:].isdigit()]
    return pd.DataFrame({"date": r["date"], "ticker": r["ticker"], "moyenne": r[cols].mean(axis=1), "desaccord": r[cols].std(axis=1, ddof=0)})


def agreement_scores(agr: pd.DataFrame, lambdas: list[float]) -> dict[str, pd.DataFrame]:
    """D23 : score = rang moyen - lambda x désaccord (borne basse prudente). lambda = 0 : l'ensemble lui-même (témoin)."""
    return {f"accord_{lam:g}": agr.assign(score=agr["moyenne"] - lam * agr["desaccord"])[["date", "ticker", "score"]] for lam in lambdas}


def rankic_by_agreement(agr: pd.DataFrame, panel: pd.DataFrame, ret: str, min_stocks: int, groups: int = 3, by: str = "desaccord") -> pd.DataFrame:
    """RankIC quotidien de l'ensemble DANS chaque groupe du jour, groupes faits sur la colonne `by` (colonne 0 = valeurs les plus basses).

    `by = "desaccord"` : test de l'idée « les prédictions sur lesquelles les modèles s'accordent sont plus fiables » (0 = accord le plus fort).
    `by = "extremite"` (D24) : 0 = rang moyen proche du milieu, dernière colonne = rang moyen le plus extrême (haut ou bas). Sans portefeuille.
    """
    agr = agr.assign(extremite=(agr["moyenne"] - 0.5).abs()) if by == "extremite" else agr
    d = agr.merge(panel[["date", "ticker", ret]], on=["date", "ticker"], how="inner").dropna()
    d["g"] = np.ceil(d.groupby("date")[by].rank(pct=True, method="first") * groups).astype(int) - 1  # 0 .. groups-1
    return pd.DataFrame({g: daily_ic(d[d["g"] == g], "moyenne", ret, "spearman", min_stocks) for g in range(groups)})


def excess_by_bucket(agr: pd.DataFrame, panel: pd.DataFrame, ret: str, min_stocks: int, buckets: int = 20) -> pd.DataFrame:
    """D24 : rendement à `ret` moyen de chaque tranche du classement du jour, MOINS la moyenne du jour (excès sur l'univers équipondéré).

    Colonnes 0 .. buckets-1, de la plus mal classée à la mieux classée (la dernière = les 100/buckets % meilleurs) ; index = date.
    Jours à moins de `min_stocks` titres : ignorés. Sans portefeuille, sans coût : ce que le classement vaut tranche par tranche.
    """
    d = agr.merge(panel[["date", "ticker", ret]], on=["date", "ticker"], how="inner").dropna()
    d = d[d.groupby("date")[ret].transform("size") >= min_stocks]
    d["exces"] = d[ret] - d.groupby("date")[ret].transform("mean")
    d["b"] = np.ceil(d.groupby("date")["moyenne"].rank(pct=True, method="first") * buckets).astype(int) - 1
    return d.groupby(["date", "b"])["exces"].mean().unstack("b")


def rankic_by_regime(ic: pd.Series, regime: pd.Series, lag: int) -> pd.DataFrame:
    """D28 : RankIC quotidien moyen dans chaque régime (une ligne par régime) + ligne « haut - bas » (dernier moins premier régime).

    t de Newey-West calculé sur la série COMPLÈTE dans l'ordre du temps : pour un régime r, x_t = IC_t x 1[t dans r] / part_r, dont la
    moyenne est exactement l'IC moyen du régime ; la différence haut - bas se traite de même (moyenne = différence des moyennes). Cela
    respecte l'autocorrélation entre jours voisins, qu'un t calculé sur les seuls jours du régime (non consécutifs) ignorerait.
    Seuls les jours qui ont à la fois un IC et un régime comptent.
    """
    d = pd.concat([ic.rename("ic"), regime.rename("r")], axis=1).dropna().sort_index()
    levels = sorted(d["r"].unique())
    x = {r: d["ic"].where(d["r"] == r, 0.0) / (d["r"] == r).mean() for r in levels}
    rows = [{"régime": r, "jours": int((d["r"] == r).sum()), "RankIC": float(x[r].mean()), "t NW": newey_west_t(x[r], lag)} for r in levels]
    diff = x[levels[-1]] - x[levels[0]]
    rows.append({"régime": "haut - bas", "jours": len(d), "RankIC": float(diff.mean()), "t NW": newey_west_t(diff, lag)})
    return pd.DataFrame(rows).set_index("régime")


def regime_table(dev: pd.DataFrame, columns: dict[str, str], regime: pd.Series, ret: str, min_stocks: int, lag: int) -> pd.DataFrame:
    """D28 : `rankic_by_regime` pour chaque série `nom -> colonne de score de dev` ; index (série, régime). Jours de test seulement (à l'appelant)."""
    out = {name: rankic_by_regime(daily_ic(dev, col, ret, "spearman", min_stocks), regime, lag) for name, col in columns.items()}
    return pd.concat(out, names=["série"])
