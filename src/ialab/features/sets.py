"""Jeux de variables pour le socle LightGBM (D17) : base3, prix12, alpha158 ; et prix12ctx (D27, B1) = prix12 + 12 variables
de taille/liquidité, bêta et risque propre sur quatre fenêtres.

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
SET_NAMES = ("base3", "prix12", "alpha158")  # jeux du socle (D17) : défaut des lignes de commande ; prix12ctx se demande explicitement
CTX_WINDOWS = (5, 20, 60, 252)  # D27 : choisies par Ayman, toutes gardées, aucune sélection d'après les résultats


@dataclass(frozen=True)
class Spec:
    name: str
    formula: str
    fn: Callable[[SimpleNamespace], pd.DataFrame]


def ohlcv_wide(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """open, high, low, close (= adj_close), volume : séances en lignes, tickers en colonnes. Un prix absent reste NaN.

    Open/High/Low sont multipliés par adj_close/close : ils suivent ainsi les dividendes comme `adj_close`.
    Un volume nul rend toute la ligne manquante (D14).
    `raw_close` : clôture ajustée des splits seulement (pas des dividendes). Pourquoi : le facteur adj_close/close dépend des
    dividendes FUTURS ; un montant échangé calculé avec adj_close mélangerait un peu d'avenir (D27). Le volume de Yahoo est
    ajusté des splits comme `close` (vérifié sur AAPL 2020-08-31 et TSLA 2022-08-25).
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
            "low": (piv("low") * f).mask(dead), "close": close.mask(dead), "volume": vol.mask(dead),
            "raw_close": raw_close.mask(dead)}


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


def make_ctx(w: dict[str, pd.DataFrame], fc: FeaturesConfig, usable: pd.DataFrame | None = None) -> SimpleNamespace:
    """Séries partagées par plusieurs variables (calculées une fois).

    `usable` (séances x tickers, booléen) : les titres de l'univers du jour. Le rendement de marché `mkt` en est la moyenne des
    rendements du jour, connue à la clôture t. Sans lui (tests), moyenne de toutes les colonnes. Pourquoi les membres seulement :
    inclure un titre avant son entrée dans l'indice ferait entrer de l'information future dans le « marché ».
    """
    o, h, l, c, v = (w[k] for k in ("open", "high", "low", "close", "volume"))
    p, pv = c.shift(1), v.shift(1)
    dc, dv = c - p, v - pv
    daily = c / p - 1
    rc = w.get("raw_close")
    return SimpleNamespace(
        o=o, h=h, l=l, c=c, v=v, p=p, pv=pv, fc=fc, daily=daily, rng=h - l + EPS,
        mkt=(daily if usable is None else daily.where(usable)).mean(axis=1), dollar=None if rc is None else rc * v,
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


def _market_stats(x: SimpleNamespace, d: int, what: str) -> pd.DataFrame:
    """Bêta (cov(r, m) / var(m)) ou risque propre (écart-type du résidu r - bêta x m), fenêtre de d séances finissant en t.

    Moments sur la fenêtre (ddof = 0) : cov = E[rm] - E[r]E[m] ; var du résidu = var(r) - cov² / var(m). Fenêtre complète exigée.
    """
    roll = lambda s: s.rolling(d, min_periods=d).mean()
    r, m = x.daily, x.mkt
    mean_r, mean_m = roll(r), roll(m)
    cov = roll(r.mul(m, axis=0)) - mean_r.mul(mean_m, axis=0)
    var_m = roll(m * m) - mean_m**2
    if what == "beta":
        return cov.div(var_m, axis=0)
    var_r = roll(r * r) - mean_r**2
    return np.sqrt((var_r - (cov**2).div(var_m, axis=0)).clip(lower=0))


def _dvol(x: SimpleNamespace, d: int) -> pd.DataFrame:
    if x.dollar is None:
        raise ValueError("dvol exige la clôture brute `raw_close` dans les données larges (ohlcv_wide)")
    return x.dollar.rolling(d, min_periods=d).mean()


def _ctx() -> list[Spec]:
    s: list[Spec] = []
    for d in CTX_WINDOWS:
        s += [Spec(f"dvol{d}", f"moyenne sur {d} séances de (clôture brute x volume)", lambda x, d=d: _dvol(x, d)),
              Spec(f"beta{d}", f"bêta sur {d} séances : cov(rendement, marché) / var(marché), marché = moyenne du jour des membres",
                   lambda x, d=d: _market_stats(x, d, "beta")),
              Spec(f"ivol{d}", f"écart-type sur {d} séances du rendement moins bêta x marché",
                   lambda x, d=d: _market_stats(x, d, "ivol"))]
    return s


def _prix12ctx() -> list[Spec]:
    return _prix12() + _ctx()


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


_SPECS = {"base3": _base3, "prix12": _prix12, "alpha158": _alpha158, "prix12ctx": _prix12ctx}


def specs(name: str) -> list[Spec]:
    if name not in _SPECS:
        raise ValueError(f"Jeu inconnu : {name} (attendu : {tuple(_SPECS)})")
    return _SPECS[name]()


def feature_names(name: str) -> list[str]:
    return [s.name for s in specs(name)]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)  # une division par ~0 n'est pas une valeur : elle est manquante


def raw_features(name: str, w: dict[str, pd.DataFrame], fc: FeaturesConfig, usable: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Valeurs brutes (avant rang), séances x tickers. Sert aux tests et à l'audit d'anti-fuite."""
    x = make_ctx(w, fc, usable)
    return {s.name: _clean(s.fn(x)) for s in specs(name)}


def usable_frame(panel: pd.DataFrame, index: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    """Séances x tickers : vrai si le titre est dans l'univers ce jour-là ET utilisable (`has_price`, D14). Sert au rang du jour et au marché."""
    rows, cs = index.get_indexer(panel["date"]), columns.get_indexer(panel["ticker"])
    if (rows < 0).any():
        raise ValueError("Date du panel absente du calendrier")
    ok = cs >= 0
    out = np.zeros((len(index), len(columns)), dtype=bool)
    out[rows[ok], cs[ok]] = panel["has_price"].to_numpy()[ok]
    return pd.DataFrame(out, index=index, columns=columns)


def build_feature_set(name: str, panel: pd.DataFrame, w: dict[str, pd.DataFrame], fc: FeaturesConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(variables en rang du jour, audit). Une ligne par ligne du panel, dans le même ordre ; float32.

    Rang du jour calculé entre les titres UTILISABLES du jour (`has_price`), comme `build_panel`.
    L'audit donne, par variable, la part de valeurs manquantes et d'infinis (avant nettoyage) sur les lignes utilisables.
    """
    idx, cols = w["close"].index, w["close"].columns
    uf = usable_frame(panel, idx, cols)
    usable = uf.to_numpy()
    rows, cs = idx.get_indexer(panel["date"]), cols.get_indexer(panel["ticker"])
    ok = cs >= 0
    x = make_ctx(w, fc, uf)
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


def leak_audit(name: str, w: dict[str, pd.DataFrame], fc: FeaturesConfig, cut: pd.Timestamp, tol: float = 1e-9,
               usable: pd.DataFrame | None = None) -> pd.DataFrame:
    """Anti-fuite : on recalcule chaque variable avec les données COUPÉES après `cut` ; jusqu'à `cut`, rien ne doit changer.

    Si une variable regardait le futur (même d'une séance), la coupure la modifierait.
    Renvoie par variable l'écart maximal et le nombre de cases dont le statut vide/rempli change.
    """
    full = raw_features(name, w, fc, usable)
    part = raw_features(name, {k: v.loc[:cut] for k, v in w.items()}, fc, None if usable is None else usable.loc[:cut])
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
    """`uv run python -m ialab.features.sets [base3 prix12 alpha158 prix12ctx]` : construit et enregistre les jeux (calcul local)."""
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
