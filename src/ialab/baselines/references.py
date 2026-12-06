"""Références naïves (D16) : momentum 12 mois, retournement 1 semaine, rendement nul.

Aucun apprentissage : un score par titre et par jour, évalué pli par pli sur le développement.
Le sens de chaque signal est fixé D'AVANCE (littérature), jamais choisi d'après l'IC observé.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ialab.config import ValidationConfig
from ialab.validation.metrics import daily_ic, summary
from ialab.validation.splits import Split, eval_mask

# nom -> (colonne du panel, sens). Momentum : les gagnants de 12 mois (hors dernier mois) continuent.
# Retournement : les gagnants de la semaine reculent, d'où le signe moins.
SIGNALS = {"momentum": ("mom_rank", 1.0), "retournement": ("rev_rank", -1.0)}
SCORES = [f"score_{n}" for n in [*SIGNALS, "nul"]]


def add_reference_scores(panel: pd.DataFrame) -> pd.DataFrame:
    """Ajoute `score_momentum`, `score_retournement` et `score_nul` (constant : il ne classe rien)."""
    return panel.assign(**{f"score_{n}": s * panel[c] for n, (c, s) in SIGNALS.items()}, score_nul=0.0)


def _summ(ic: pd.Series, lag: int) -> dict:
    # Un score constant n'a pas d'IC : on l'affiche comme indéfini (jours = 0), jamais comme un 0 fabriqué.
    if ic.empty:
        return {"jours": 0, **{k: np.nan for k in ["IC moyen", "écart-type", "ICIR", "t classique", "t Newey-West", "jours IC > 0 (%)"]}}
    return summary(ic, lag)


def evaluate(dev: pd.DataFrame, split: Split, vc: ValidationConfig, horizon: int, scores: list[str] = SCORES) -> pd.DataFrame:
    """Une ligne par (pli, score, méthode) + des lignes « tous » (IC quotidiens de tous les plis bout à bout).

    `dev` doit venir de `development()` : une date sous clé lève une erreur.
    """
    if dev["date"].max() > split.dev_end:
        raise ValueError("Des lignes de la période sous clé sont présentes : passer par development()")
    ret, rows, pooled, n_miss, n_all = f"fwd_ret_{horizon}", [], {}, 0, 0
    for f in split.folds:
        te = dev[eval_mask(dev["date"], f)]
        miss = 100 * (~te["has_price"]).mean()
        n_miss, n_all = n_miss + int((~te["has_price"]).sum()), n_all + len(te)
        for s in scores:
            for m in ("pearson", "spearman"):
                ic = daily_ic(te, s, ret, m, vc.min_stocks_per_day)
                pooled.setdefault((s, m), []).append(ic)
                rows.append({"pli": f.name, "score": s, "méthode": m, "sans prix (%)": miss, **_summ(ic, vc.nw_lag)})
    for (s, m), ics in pooled.items():
        rows.append({"pli": "tous", "score": s, "méthode": m, "sans prix (%)": 100 * n_miss / n_all,
                     **_summ(pd.concat(ics), vc.nw_lag)})
    return pd.DataFrame(rows)
