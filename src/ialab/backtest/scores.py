"""Scores à backtester (D20) : références naïves et prédictions déjà calculées (jamais de réentraînement ici)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ialab.baselines.references import SIGNALS, add_reference_scores
from ialab.models.zoo import MODELS, ensemble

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
