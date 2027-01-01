"""Backtest d'un portefeuille long seul, net de coûts (D20).

Chaque jour de signal `t`, on achète les meilleurs scores à la clôture `t + lag` et on les garde `hold` séances (D13).
Comme la cible, l'horizon est de `hold` jours : on détient donc `hold` sous-portefeuilles décalés d'un jour, chacun
rééquilibré tous les `hold` jours, chacun avec 1/`hold` du capital (portefeuilles « empilés », Jegadeesh-Titman).
Le rendement du jour est la moyenne des rendements du jour de ces sous-portefeuilles (achat-conservation, sans rééquilibrage
intermédiaire). Le coût d'un rééquilibrage = points de base x montant échangé = sum |poids neuf - poids précédent|.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ialab.config import BacktestConfig
from ialab.validation.metrics import newey_west_t
from ialab.validation.splits import Split

SCHEMES = ("egal", "rang")  # poids égaux ; poids décroissant linéairement avec le classement (le meilleur pèse k fois le dernier)
BENCH = "univers"  # tous les titres du jour, poids égaux : repère « le marché », mêmes mécanique et coûts


def target_weights(score: np.ndarray, frac: float, scheme: str) -> np.ndarray:
    """Poids cibles (jours x titres). Un score vide n'est jamais choisi. `scheme` : "egal", "rang" ou "univers" (tous les titres)."""
    W = np.zeros(score.shape)
    for t in range(len(score)):
        idx = np.flatnonzero(~np.isnan(score[t]))
        n = len(idx)
        if n == 0:
            raise ValueError(f"Aucun score le jour {t} : portefeuille impossible")
        if scheme == BENCH:
            W[t, idx] = 1 / n
            continue
        k = max(1, math.ceil(frac * n))
        top = idx[np.argsort(-score[t, idx], kind="stable")[:k]]  # égalité : ordre des colonnes, reproductible
        W[t, top] = np.full(k, 1 / k) if scheme == "egal" else np.arange(k, 0, -1) / (k * (k + 1) / 2)
    return W


def smooth_scores(score: np.ndarray, m: int) -> np.ndarray:
    """Moyenne des `m` derniers rangs du jour (0 à 1) : passé seul, jamais un jour futur. Sans score aujourd'hui : vide.

    On moyenne des rangs et non des scores bruts, car l'échelle des scores d'un modèle change d'un jour à l'autre.
    Les `m - 1` premiers jours de test (et ceux qui suivent un changement d'année de modèle) mélangent moins de jours ou deux modèles.
    """
    ranks = pd.DataFrame(score).rank(axis=1, pct=True)
    return ranks.rolling(m, min_periods=1).mean().where(~np.isnan(score)).to_numpy()


def buffered_weights(score: np.ndarray, frac: float, keep_frac: float, hold: int) -> np.ndarray:
    """Poids égaux avec marge : un titre déjà détenu reste tant qu'il est dans les `keep_frac` meilleurs du jour.

    « Déjà détenu » se lit par sous-portefeuille : le précédent de t est le signal t - `hold` (même rang modulo `hold`).
    Les places libres sont remplies par les meilleurs scores restants, pour toujours détenir k = ceil(frac x n) titres.
    """
    W = np.zeros(score.shape)
    held: dict[int, np.ndarray] = {}
    for t in range(len(score)):
        idx = np.flatnonzero(~np.isnan(score[t]))
        n = len(idx)
        if n == 0:
            raise ValueError(f"Aucun score le jour {t} : portefeuille impossible")
        k, kk = max(1, math.ceil(frac * n)), max(1, math.ceil(keep_frac * n))
        order = idx[np.argsort(-score[t, idx], kind="stable")]  # meilleur d'abord, égalité : ordre des colonnes
        zone = set(order[:kk])
        prev = set(held.get(t % hold, ()))
        chosen = [j for j in order if j in zone and j in prev][:k]  # gardés, meilleurs d'abord (au plus k)
        taken = set(chosen)
        chosen += [j for j in order if j not in taken][:k - len(chosen)]
        held[t % hold] = np.array(chosen)
        W[t, chosen] = 1 / k
    return W


def price_ratios(adj: np.ndarray, first: int, n_sig: int, lag: int, hold: int) -> np.ndarray:
    """R[s, d, j] = prix du titre j à la clôture `first+s+lag+d` / prix à l'entrée `first+s+lag`, d = 0..hold.

    NaN partout si l'entrée ou la sortie manque (même règle que `fwd_ret_5`) ; un prix manquant entre les deux est reporté
    (valeur inchangée), ce qui n'a d'effet que sur le chemin quotidien, pas sur le rendement total.
    """
    if first + lag + hold + n_sig > len(adj):
        raise ValueError("Prix insuffisants pour détenir le dernier signal jusqu'à sa sortie")
    ff = pd.DataFrame(adj).ffill().to_numpy()
    entry = adj[first + lag:first + lag + n_sig]
    R = np.stack([ff[first + lag + d:first + lag + d + n_sig] / entry for d in range(hold + 1)], axis=1)
    bad = np.isnan(entry) | np.isnan(adj[first + lag + hold:first + lag + hold + n_sig])
    return np.where(bad[:, None, :], np.nan, R)


def run_strategy(W: np.ndarray, R: np.ndarray, lag: int, hold: int) -> pd.DataFrame:
    """Rendement brut quotidien, rotation et part écartée. Index `u` = séances depuis le premier signal.

    Un titre dont le prix d'entrée ou de sortie manque est retiré et les poids sont renormalisés : jamais d'imputation,
    mais la part de poids retirée (`ecarte`) est rapportée. Les titres radiés ou en faillite disparaissent ainsi du calcul,
    ce qui rend le résultat optimiste (limite connue, D12).
    """
    n_sig = len(W)
    valid = ~np.isnan(R[:, hold, :])
    kept = (W * valid).sum(1)
    if (kept <= 0).any():
        raise ValueError("Un portefeuille n'a aucun titre valide")
    Wk = W * valid / kept[:, None]
    v = np.einsum("sj,sdj->sd", Wk, np.where(valid[:, None, :], R, 0.0))  # valeur du sous-portefeuille, d = 0..hold
    rho = v[:, 1:] / v[:, :-1] - 1  # rendement du jour d (1..hold) de chaque sous-portefeuille
    turnover = np.full(n_sig, np.nan)
    turnover[hold:] = np.abs(Wk[hold:] - Wk[:-hold]).sum(1)  # même sous-portefeuille = signal d'il y a `hold` jours
    u = np.arange(lag + hold, n_sig + lag)  # jours où les `hold` sous-portefeuilles sont tous investis et la rotation connue
    gross = sum(rho[u - lag - d, d - 1] for d in range(1, hold + 1)) / hold
    return pd.DataFrame({"u": u, "brut": gross, "rotation": turnover[u - lag], "ecarte": 1 - kept[u - lag] / W.sum(1)[u - lag]})


def net_returns(df: pd.DataFrame, bps: float, hold: int) -> pd.Series:
    """Rendement net : le sous-portefeuille qui entre ce jour-là porte 1/hold du capital et paie bps x rotation."""
    return df["brut"] - bps * 1e-4 * df["rotation"] / hold


def performance(df: pd.DataFrame, bps: float, hold: int, ppy: int) -> dict:
    net = net_returns(df, bps, hold)
    eq = (1 + net).cumprod()
    vol = net.std(ddof=1) * math.sqrt(ppy)
    return {"rendement brut (%/an)": 100 * df["brut"].mean() * ppy, "rendement net (%/an)": 100 * net.mean() * ppy,
            "volatilité (%/an)": 100 * vol, "Sharpe net": net.mean() * ppy / vol if vol > 0 else np.nan,
            "perte max (%)": 100 * (eq / eq.cummax() - 1).min(), "rotation moyenne": df["rotation"].mean(),
            "titres écartés (%)": 100 * df["ecarte"].mean()}


def backtest(scores: dict[str, pd.DataFrame], universe: pd.DataFrame, adj: pd.DataFrame, split: Split, bc: BacktestConfig,
             lag: int, hold: int, min_stocks: int) -> dict[tuple[str, str], pd.DataFrame]:
    """`scores[label]` : colonnes (date, ticker, score) sur les jours de test ; `universe` : (date, ticker) utilisables (a un prix).

    Signaux de `split.folds[0].test_start` à `split.dev_end` ; prix lus au plus tard à `split.lock_start` (sortie du dernier
    signal, convention D15). Renvoie {(série, pondération): quotidien} ; la clé (BENCH, BENCH) est le repère.
    """
    R, matrix, dates = _prepare(adj, split, lag, hold)
    u = universe.assign(one=1.0)
    out = {(BENCH, BENCH): _run(matrix(u, "one"), R, bc, lag, hold, min_stocks, BENCH, dates)}
    for label, df in scores.items():
        S = matrix(df, "score")
        for scheme in SCHEMES:
            out[(label, scheme)] = _run(S, R, bc, lag, hold, min_stocks, scheme, dates)
    return out


def _prepare(adj: pd.DataFrame, split: Split, lag: int, hold: int):
    """Ratios de prix, fonction (table longue -> matrice jours x titres) et dates des séances investies."""
    adj = adj.loc[:split.lock_start]  # rien au-delà de la sortie du dernier signal de développement
    cal = adj.index
    first = cal.get_loc(split.folds[0].test_start)
    # Dernier signal : celui de dev_end, ou plus tôt si sa sortie (entrée + `hold`) tomberait après le dernier prix lisible (clôture de
    # lock_start). Avec hold = horizon de la cible, rien n'est raccourci (D15) ; une détention plus longue perd ses derniers signaux (D22).
    n_sig = min(cal.get_loc(split.dev_end), len(cal) - 1 - lag - hold) - first + 1
    days, dates = cal[first:first + n_sig], cal[first:]
    R = price_ratios(adj.to_numpy(), first, n_sig, lag, hold)

    def matrix(df: pd.DataFrame, col: str) -> np.ndarray:
        d = df[df["date"].isin(days)]
        return d.pivot(index="date", columns="ticker", values=col).reindex(index=days, columns=adj.columns).to_numpy()

    return R, matrix, dates


def variant_specs(bc: BacktestConfig) -> dict[str, tuple[int | None, float | None]]:
    """D21, temps 1 : chaque levier seul. {nom: (lissage m, marge q)} ; « base » = le portefeuille du D20 à poids égaux."""
    return {"base": (None, None)} | {f"m{m}": (m, None) for m in bc.smooth_days} | {f"q{round(100 * q)}": (None, q) for q in bc.buffer_fractions}


def rotation_backtest(scores: dict[str, pd.DataFrame], universe: pd.DataFrame, adj: pd.DataFrame, split: Split, bc: BacktestConfig,
                      lag: int, hold: int, min_stocks: int, specs: dict | None = None) -> dict[tuple[str, str], pd.DataFrame]:
    """D21 : mêmes portefeuilles que `backtest`, poids égaux, avec lissage et/ou marge. Clé : (série, variante) ; repère : (BENCH, BENCH)."""
    R, matrix, dates = _prepare(adj, split, lag, hold)
    out = {(BENCH, BENCH): _run(matrix(universe.assign(one=1.0), "one"), R, bc, lag, hold, min_stocks, BENCH, dates)}
    for label, df in scores.items():
        S = matrix(df, "score")
        for name, (m, q) in (specs or variant_specs(bc)).items():
            out[(label, name)] = _run(S, R, bc, lag, hold, min_stocks, "egal", dates, smooth=m, keep=q)
    return out


def _run(S: np.ndarray, R: np.ndarray, bc: BacktestConfig, lag: int, hold: int, min_stocks: int, scheme: str, dates: pd.DatetimeIndex,
         smooth: int | None = None, keep: float | None = None) -> pd.DataFrame:
    n = (~np.isnan(S)).sum(1)
    if (n < min_stocks).any():
        raise ValueError(f"{(n < min_stocks).sum()} jour(s) avec moins de {min_stocks} scores : signal trop pauvre pour un portefeuille")
    if smooth:
        S = smooth_scores(S, smooth)
    W = target_weights(S, bc.top_fraction, scheme) if keep is None else buffered_weights(S, bc.top_fraction, keep, hold)
    df = run_strategy(W, R, lag, hold)
    return df.set_index(dates[df["u"].to_numpy()].rename("date")).drop(columns="u")


def summary_table(res: dict, bc: BacktestConfig, hold: int, vc_nw_lag: int, bps: float | None = None) -> pd.DataFrame:
    """Un tableau : toutes les stratégies, coût principal (ou `bps`), écart au repère « univers » (rendement net, ratio d'information, t NW)."""
    bps = bc.cost_bps if bps is None else bps
    ppy, bench = bc.days_per_year, net_returns(res[(BENCH, BENCH)], bps, hold).to_numpy()
    rows = {}
    for key, df in res.items():
        r = performance(df, bps, hold, ppy)
        ex = pd.Series(net_returns(df, bps, hold).to_numpy() - bench)
        sd = ex.std(ddof=1)
        r |= {"excès net vs univers (%/an)": 100 * ex.mean() * ppy, "ratio d'information": ex.mean() * ppy / (sd * math.sqrt(ppy)) if sd > 0 else np.nan,
              "t NW de l'excès": newey_west_t(ex, vc_nw_lag) if sd > 0 else np.nan}
        rows[key] = r
    return pd.DataFrame(rows).T.rename_axis(["série", "pondération"])
