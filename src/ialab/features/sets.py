"""Trois jeux de variables pour le socle LightGBM (D17) : base3, prix12, alpha158.

Toutes les variables sont calculées à la clôture t avec des données ≤ t, puis transformées en rang du jour (0, 1]
entre les titres utilisables du jour (même règle que D13). Chaque variable est définie UNE fois, avec sa formule
en texte, pour que le code, l'audit et le notebook partagent la même source.

alpha158 reprend les formules de Qlib (`Alpha158DL.get_feature_config`, microsoft/qlib branche main, lu le 2026-12-07),
SAUF `VWAP0` : yfinance ne fournit pas de VWAP, on n'invente pas de substitut (157 variables au lieu de 158).
Écarts assumés avec Qlib : fenêtres complètes exigées (Qlib accepte des fenêtres partielles au début de l'historique,
`min_periods=1`) ; pas de seuil `isclose(std, 0, atol=2e-5)` (il dépend de l'échelle des prix de Qlib) : un écart-type
exactement nul donne NaN. Open/High/Low sont ramenés à l'échelle de `adj_close` (facteur adj_close/close).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ialab.config import Config, FeaturesConfig
from ialab.features.panel import wide_prices

EPS = 1e-12  # même constante que Qlib dans les rapports avec dénominateur possiblement nul
WINDOWS = (5, 10, 20, 30, 60)
SET_NAMES = ("base3", "prix12", "alpha158")


@dataclass(frozen=True)
class Spec:
    name: str
    formula: str
    fn: Callable[[SimpleNamespace], pd.DataFrame]


def ohlcv_wide(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """open, high, low, close (= adj_close), volume : séances en lignes, tickers en colonnes. Un prix absent reste NaN.

    Open/High/Low sont multipliés par adj_close/close : ils suivent ainsi les dividendes comme `adj_close`.
    Un volume nul rend toute la ligne manquante (D14).
    """
    close = wide_prices(prices, calendar)  # adj_close, vérifié strictement positif
    piv = lambda col: prices.pivot(index="date", columns="ticker", values=col).reindex(index=calendar, columns=close.columns)
    raw_close = piv("close")
    if (raw_close <= 0).any().any():
        raise ValueError("Close nul ou négatif")
    f = close / raw_close
    vol = piv("volume").astype(float)
    dead = vol == 0
    return {"open": (piv("open") * f).mask(dead), "high": (piv("high") * f).mask(dead),
            "low": (piv("low") * f).mask(dead), "close": close.mask(dead), "volume": vol.mask(dead)}


def _gt(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    # Une comparaison avec NaN vaut False : sans ce masque, un prix manquant compterait comme « jour sans hausse ».
    return (a > b).astype(float).where(a.notna() & b.notna())


def _r(x: pd.DataFrame, d: int):
    return x.rolling(d, min_periods=d)


def _ols(y: pd.DataFrame, d: int, what: str) -> pd.DataFrame:
    """Régression linéaire de y sur 0..d-1 dans une fenêtre glissante de d séances (comme Slope/Rsquare/Resi de Qlib).

    `what` : slope | rsq | resi (écart du dernier point à la droite) | idxmax | idxmin (position 1..d du plus haut/bas).
    Traité par blocs de colonnes pour borner la mémoire.
    """
    a = y.to_numpy(float)
    out = np.full(a.shape, np.nan)
    if a.shape[0] < d:  # historique plus court que la fenêtre : aucune valeur
        return pd.DataFrame(out, index=y.index, columns=y.columns)
    xc = np.arange(d) - (d - 1) / 2
    sxx = float((xc**2).sum())
    for j in range(0, a.shape[1], 128):
        w = sliding_window_view(a[:, j:j + 128], d, axis=0)  # (T-d+1, n, d)
        if what in ("idxmax", "idxmin"):
            pos = (w.argmax(-1) if what == "idxmax" else w.argmin(-1)) + 1  # 1 = plus ancien, comme Qlib
            res = np.where(np.isnan(w).any(-1), np.nan, pos.astype(float))
        else:
            ybar = w.mean(-1)
            sxy = w @ xc  # somme(xc) = 0, donc pas besoin de centrer y
            slope = sxy / sxx
            if what == "slope":
                res = slope
            elif what == "resi":
                res = w[..., -1] - ybar - slope * xc[-1]
            else:
                syy = ((w - ybar[..., None]) ** 2).sum(-1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    res = np.where(syy > 0, sxy**2 / (sxx * syy), np.nan)
        out[d - 1:, j:j + 128] = res
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def make_ctx(w: dict[str, pd.DataFrame], fc: FeaturesConfig) -> SimpleNamespace:
    """Séries partagées par plusieurs variables (calculées une fois)."""
    o, h, l, c, v = (w[k] for k in ("open", "high", "low", "close", "volume"))
    p, pv = c.shift(1), v.shift(1)
    dc, dv = c - p, v - pv
    return SimpleNamespace(
        o=o, h=h, l=l, c=c, v=v, p=p, pv=pv, fc=fc, daily=c / p - 1, rng=h - l + EPS,
        top=np.maximum(o, c), bot=np.minimum(o, c),
        up=dc.clip(lower=0), dn=(-dc).clip(lower=0), ab=dc.abs(),
        vup=dv.clip(lower=0), vdn=(-dv).clip(lower=0), vab=dv.abs(),
        wv=(c / p - 1).abs() * v, logv=np.log(v + 1), lvr=np.log(v / pv + 1), cr=c / p,
    )


def _base3() -> list[Spec]:
    return [
        Spec("mom", "adj[t-21] / adj[t-252] - 1", lambda x: x.c.shift(x.fc.momentum_skip) / x.c.shift(x.fc.momentum_window) - 1),
        Spec("rev", "adj[t] / adj[t-5] - 1", lambda x: x.c / x.c.shift(x.fc.reversal_window) - 1),
        Spec("vol", "écart-type des rendements quotidiens sur 20 séances", lambda x: _r(x.daily, x.fc.vol_window).std()),
    ]


def _prix12() -> list[Spec]:
    s = _base3()
    s += [Spec(f"ret{k}", f"adj[t] / adj[t-{k}] - 1", lambda x, k=k: x.c / x.c.shift(k) - 1) for k in (1, 10, 20, 60, 120)]
    s += [
        Spec("vol60", "écart-type des rendements quotidiens sur 60 séances", lambda x: _r(x.daily, 60).std()),
        Spec("high252", "adj[t] / max(adj, 252 séances) - 1", lambda x: x.c / _r(x.c, 252).max() - 1),
        Spec("volratio", "moyenne(volume, 5) / moyenne(volume, 60)", lambda x: _r(x.v, 5).mean() / _r(x.v, 60).mean()),
        Spec("maxret20", "maximum du rendement quotidien sur 20 séances", lambda x: _r(x.daily, 20).max()),
    ]
    return s


def _alpha158() -> list[Spec]:
    s = [
        Spec("KMID", "($close-$open)/$open", lambda x: (x.c - x.o) / x.o),
        Spec("KLEN", "($high-$low)/$open", lambda x: (x.h - x.l) / x.o),
        Spec("KMID2", "($close-$open)/($high-$low+1e-12)", lambda x: (x.c - x.o) / x.rng),
        Spec("KUP", "($high-Greater($open,$close))/$open", lambda x: (x.h - x.top) / x.o),
        Spec("KUP2", "($high-Greater($open,$close))/($high-$low+1e-12)", lambda x: (x.h - x.top) / x.rng),
        Spec("KLOW", "(Less($open,$close)-$low)/$open", lambda x: (x.bot - x.l) / x.o),
        Spec("KLOW2", "(Less($open,$close)-$low)/($high-$low+1e-12)", lambda x: (x.bot - x.l) / x.rng),
        Spec("KSFT", "(2*$close-$high-$low)/$open", lambda x: (2 * x.c - x.h - x.l) / x.o),
        Spec("KSFT2", "(2*$close-$high-$low)/($high-$low+1e-12)", lambda x: (2 * x.c - x.h - x.l) / x.rng),
        Spec("OPEN0", "$open/$close", lambda x: x.o / x.c),
        Spec("HIGH0", "$high/$close", lambda x: x.h / x.c),
        Spec("LOW0", "$low/$close", lambda x: x.l / x.c),
    ]
    # (opérateur, formule Qlib avec {d}, fonction de (ctx, d)) : dans l'ordre de Qlib, une fenêtre après l'autre
    ops = [
        ("ROC", "Ref($close,{d})/$close", lambda x, d: x.c.shift(d) / x.c),
        ("MA", "Mean($close,{d})/$close", lambda x, d: _r(x.c, d).mean() / x.c),
        ("STD", "Std($close,{d})/$close", lambda x, d: _r(x.c, d).std() / x.c),
        ("BETA", "Slope($close,{d})/$close", lambda x, d: _ols(x.c, d, "slope") / x.c),
        ("RSQR", "Rsquare($close,{d})", lambda x, d: _ols(x.c, d, "rsq")),
        ("RESI", "Resi($close,{d})/$close", lambda x, d: _ols(x.c, d, "resi") / x.c),
        ("MAX", "Max($high,{d})/$close", lambda x, d: _r(x.h, d).max() / x.c),
        ("MIN", "Min($low,{d})/$close", lambda x, d: _r(x.l, d).min() / x.c),
        ("QTLU", "Quantile($close,{d},0.8)/$close", lambda x, d: _r(x.c, d).quantile(0.8) / x.c),
        ("QTLD", "Quantile($close,{d},0.2)/$close", lambda x, d: _r(x.c, d).quantile(0.2) / x.c),
        ("RANK", "Rank($close,{d})", lambda x, d: _r(x.c, d).rank(pct=True)),
        ("RSV", "($close-Min($low,{d}))/(Max($high,{d})-Min($low,{d})+1e-12)",
         lambda x, d: (x.c - _r(x.l, d).min()) / (_r(x.h, d).max() - _r(x.l, d).min() + EPS)),
        ("IMAX", "IdxMax($high,{d})/{d}", lambda x, d: _ols(x.h, d, "idxmax") / d),
        ("IMIN", "IdxMin($low,{d})/{d}", lambda x, d: _ols(x.l, d, "idxmin") / d),
        ("IMXD", "(IdxMax($high,{d})-IdxMin($low,{d}))/{d}", lambda x, d: (_ols(x.h, d, "idxmax") - _ols(x.l, d, "idxmin")) / d),
        ("CORR", "Corr($close,Log($volume+1),{d})", lambda x, d: _r(x.c, d).corr(x.logv)),
        ("CORD", "Corr($close/Ref($close,1),Log($volume/Ref($volume,1)+1),{d})", lambda x, d: _r(x.cr, d).corr(x.lvr)),
        ("CNTP", "Mean($close>Ref($close,1),{d})", lambda x, d: _r(_gt(x.c, x.p), d).mean()),
        ("CNTN", "Mean($close<Ref($close,1),{d})", lambda x, d: _r(_gt(x.p, x.c), d).mean()),
        ("CNTD", "Mean($close>Ref($close,1),{d})-Mean($close<Ref($close,1),{d})",
         lambda x, d: _r(_gt(x.c, x.p), d).mean() - _r(_gt(x.p, x.c), d).mean()),
        ("SUMP", "Sum(Greater($close-Ref($close,1),0),{d})/(Sum(Abs($close-Ref($close,1)),{d})+1e-12)",
         lambda x, d: _r(x.up, d).sum() / (_r(x.ab, d).sum() + EPS)),
        ("SUMN", "Sum(Greater(Ref($close,1)-$close,0),{d})/(Sum(Abs($close-Ref($close,1)),{d})+1e-12)",
         lambda x, d: _r(x.dn, d).sum() / (_r(x.ab, d).sum() + EPS)),
        ("SUMD", "(Sum(Greater($close-Ref($close,1),0),{d})-Sum(Greater(Ref($close,1)-$close,0),{d}))/(Sum(Abs($close-Ref($close,1)),{d})+1e-12)",
         lambda x, d: (_r(x.up, d).sum() - _r(x.dn, d).sum()) / (_r(x.ab, d).sum() + EPS)),
        ("VMA", "Mean($volume,{d})/($volume+1e-12)", lambda x, d: _r(x.v, d).mean() / (x.v + EPS)),
        ("VSTD", "Std($volume,{d})/($volume+1e-12)", lambda x, d: _r(x.v, d).std() / (x.v + EPS)),
        ("WVMA", "Std(Abs($close/Ref($close,1)-1)*$volume,{d})/(Mean(Abs($close/Ref($close,1)-1)*$volume,{d})+1e-12)",
         lambda x, d: _r(x.wv, d).std() / (_r(x.wv, d).mean() + EPS)),
        ("VSUMP", "Sum(Greater($volume-Ref($volume,1),0),{d})/(Sum(Abs($volume-Ref($volume,1)),{d})+1e-12)",
         lambda x, d: _r(x.vup, d).sum() / (_r(x.vab, d).sum() + EPS)),
        ("VSUMN", "Sum(Greater(Ref($volume,1)-$volume,0),{d})/(Sum(Abs($volume-Ref($volume,1)),{d})+1e-12)",
         lambda x, d: _r(x.vdn, d).sum() / (_r(x.vab, d).sum() + EPS)),
        ("VSUMD", "(Sum(Greater($volume-Ref($volume,1),0),{d})-Sum(Greater(Ref($volume,1)-$volume,0),{d}))/(Sum(Abs($volume-Ref($volume,1)),{d})+1e-12)",
         lambda x, d: (_r(x.vup, d).sum() - _r(x.vdn, d).sum()) / (_r(x.vab, d).sum() + EPS)),
    ]
    for op, formula, fn in ops:
        s += [Spec(f"{op}{d}", formula.format(d=d), lambda x, d=d, fn=fn: fn(x, d)) for d in WINDOWS]
    return s


_SPECS = {"base3": _base3, "prix12": _prix12, "alpha158": _alpha158}


def specs(name: str) -> list[Spec]:
    if name not in _SPECS:
        raise ValueError(f"Jeu inconnu : {name} (attendu : {SET_NAMES})")
    return _SPECS[name]()


def feature_names(name: str) -> list[str]:
    return [s.name for s in specs(name)]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)  # une division par ~0 n'est pas une valeur : elle est manquante


def raw_features(name: str, w: dict[str, pd.DataFrame], fc: FeaturesConfig) -> dict[str, pd.DataFrame]:
    """Valeurs brutes (avant rang), séances x tickers. Sert aux tests et à l'audit d'anti-fuite."""
    x = make_ctx(w, fc)
    return {s.name: _clean(s.fn(x)) for s in specs(name)}


def build_feature_set(name: str, panel: pd.DataFrame, w: dict[str, pd.DataFrame], fc: FeaturesConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(variables en rang du jour, audit). Une ligne par ligne du panel, dans le même ordre ; float32.

    Rang du jour calculé entre les titres UTILISABLES du jour (`has_price`), comme `build_panel`.
    L'audit donne, par variable, la part de valeurs manquantes et d'infinis (avant nettoyage) sur les lignes utilisables.
    """
    x = make_ctx(w, fc)
    idx, cols = x.c.index, x.c.columns
    rows, cs = idx.get_indexer(panel["date"]), cols.get_indexer(panel["ticker"])
    if (rows < 0).any():
        raise ValueError("Date du panel absente du calendrier")
    ok = cs >= 0
    usable = np.zeros(x.c.shape, dtype=bool)
    usable[rows[ok], cs[ok]] = panel["has_price"].to_numpy()[ok]
    n_use = int(usable.sum())
    out = {"date": panel["date"].to_numpy(), "ticker": panel["ticker"].to_numpy()}
    audit = []
    for s in specs(name):
        raw = s.fn(x)
        vals = raw.to_numpy()
        n_inf = int(np.isinf(vals[usable]).sum())
        ranked = _clean(raw).where(usable).rank(axis=1, pct=True).to_numpy()
        col = np.full(len(panel), np.nan, dtype=np.float32)
        col[ok] = ranked[rows[ok], cs[ok]]
        out[s.name] = col
        audit.append({"variable": s.name, "formule": s.formula, "lignes utilisables": n_use,
                      "vides (%)": 100 * (1 - np.isfinite(vals[usable]).mean()), "infinis": n_inf})
    return pd.DataFrame(out), pd.DataFrame(audit).set_index("variable")


def leak_audit(name: str, w: dict[str, pd.DataFrame], fc: FeaturesConfig, cut: pd.Timestamp, tol: float = 1e-9) -> pd.DataFrame:
    """Anti-fuite : on recalcule chaque variable avec les données COUPÉES après `cut` ; jusqu'à `cut`, rien ne doit changer.

    Si une variable regardait le futur (même d'une séance), la coupure la modifierait.
    Renvoie par variable l'écart maximal et le nombre de cases dont le statut vide/rempli change.
    """
    full = raw_features(name, w, fc)
    part = raw_features(name, {k: v.loc[:cut] for k, v in w.items()}, fc)
    rows = []
    for n in full:
        a, b = full[n].loc[:cut].to_numpy(), part[n].to_numpy()
        both = np.isfinite(a) & np.isfinite(b)
        diff = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
        flips = int((np.isnan(a) != np.isnan(b)).sum())
        rows.append({"variable": n, "écart max": diff, "cases vide/rempli changées": flips, "ok": diff <= tol and flips == 0})
    return pd.DataFrame(rows).set_index("variable")


def features_path(cfg: Config, name: str) -> Path:
    return cfg.model.features_dir / f"{name}.parquet"


def _main() -> None:
    """`uv run python -m ialab.features.sets [base3 prix12 alpha158]` : construit et enregistre les jeux (calcul local)."""
    import sys
    import time

    from ialab.config import load_config
    from ialab.features.panel import build_full_panel

    cfg = load_config()
    names = sys.argv[1:] or list(SET_NAMES)
    panel, prices, full = build_full_panel(cfg)
    w = ohlcv_wide(prices, full)
    cfg.model.features_dir.mkdir(parents=True, exist_ok=True)
    for n in names:
        t = time.time()
        feats, audit = build_feature_set(n, panel, w, cfg.features)
        feats.to_parquet(features_path(cfg, n), index=False)
        audit.to_parquet(cfg.model.features_dir / f"{n}_audit.parquet")
        print(n, feats.shape, f"{time.time() - t:.0f} s", features_path(cfg, n))


if __name__ == "__main__":
    _main()
