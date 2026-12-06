"""IC, RankIC, ICIR du jour, et t de Newey-West (D15).

IC = corrélation de Pearson entre la prédiction et le rendement brut, calculée chaque jour entre les titres.
RankIC = même chose avec des rangs (Spearman). ICIR = moyenne de l'IC quotidien / son écart-type.
Les cibles se chevauchent : les IC de jours voisins sont corrélés, d'où le t de Newey-West.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_ic(df: pd.DataFrame, pred: str, ret: str, method: str = "pearson", min_stocks: int = 20) -> pd.Series:
    """IC de chaque jour (index = date). Jours à moins de `min_stocks` titres complets : ignorés (NaN écartés)."""
    if method not in {"pearson", "spearman"}:
        raise ValueError(method)
    d = df[["date", pred, ret]].dropna()
    g = d.groupby("date")
    d = d[g[pred].transform("size") >= min_stocks]
    if method == "spearman":
        d = d.assign(**{c: d.groupby("date")[c].rank() for c in (pred, ret)})
    g = d.groupby("date")
    x = d[pred] - g[pred].transform("mean")
    y = d[ret] - g[ret].transform("mean")
    num = (x * y).groupby(d["date"]).sum()
    den = np.sqrt((x**2).groupby(d["date"]).sum() * (y**2).groupby(d["date"]).sum())
    return (num / den.where(den > 0)).dropna().rename("ic")


def icir(ic: pd.Series) -> float:
    return float(ic.mean() / ic.std(ddof=1))


def newey_west_t(x: pd.Series, lag: int) -> float:
    """t de la moyenne avec variance de Newey-West (poids de Bartlett). lag=0 : t classique (variance non corrigée)."""
    v = x.dropna().to_numpy()
    n = len(v)
    e = v - v.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(v.mean() / np.sqrt(s / n))


def summary(ic: pd.Series, lag: int) -> dict:
    return {"jours": len(ic), "IC moyen": ic.mean(), "écart-type": ic.std(ddof=1), "ICIR": icir(ic),
            "t classique": newey_west_t(ic, 0), "t Newey-West": newey_west_t(ic, lag),
            "jours IC > 0 (%)": 100 * (ic > 0).mean()}
