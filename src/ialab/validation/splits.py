"""Découpage walk-forward avec purge, et période sous clé (D15).

Règle de purge : la cible d'une ligne du jour t utilise des prix jusqu'à la séance t + `offset`
(offset = entry_lag + horizon). Une ligne d'entraînement n'est admise que si cette sortie tombe au plus tard
le premier jour de test : sinon sa cible partage des rendements avec la cible de test (fuite).
La même règle sépare le développement de la période sous clé.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ialab.config import FeaturesConfig, ValidationConfig


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: pd.Timestamp  # dernier jour d'entraînement (inclus)
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass(frozen=True)
class Split:
    offset: int
    folds: list[Fold]
    dev_end: pd.Timestamp  # dernier jour du développement (inclus)
    lock_start: pd.Timestamp  # premier jour sous clé


def exit_date(calendar: pd.DatetimeIndex, date, offset: int) -> pd.Timestamp:
    """Séance du dernier prix utilisé par la cible du jour `date`."""
    return calendar[calendar.get_loc(pd.Timestamp(date)) + offset]


def make_split(calendar: pd.DatetimeIndex, panel_start, fc: FeaturesConfig, vc: ValidationConfig) -> Split:
    """`calendar` doit couvrir la période entière (séances). Lève une erreur si les dates demandées sont incohérentes."""
    offset = fc.entry_lag + max(fc.horizons)
    lock_i = int(calendar.searchsorted(pd.Timestamp(vc.lock_start)))
    dev_end_i = lock_i - offset
    first_i = int(calendar.searchsorted(pd.Timestamp(panel_start)))
    if dev_end_i <= first_i:
        raise ValueError("La période sous clé laisse trop peu de développement")
    folds = []
    for y in range(vc.first_test_year, calendar[dev_end_i].year + 1):
        ts_i = int(calendar.searchsorted(pd.Timestamp(year=y, month=1, day=1)))
        if ts_i > dev_end_i:
            break
        te_i = min(int(calendar.searchsorted(pd.Timestamp(year=y + 1, month=1, day=1))) - 1, dev_end_i)
        train_end_i = ts_i - offset
        if train_end_i <= first_i:
            raise ValueError(f"Pli {y} : pas d'entraînement avant la purge")
        folds.append(Fold(str(y), calendar[train_end_i], calendar[ts_i], calendar[te_i]))
    if not folds:
        raise ValueError("Aucun pli de test")
    return Split(offset, folds, calendar[dev_end_i], calendar[lock_i])


def train_mask(dates: pd.Series, fold: Fold) -> pd.Series:
    return dates <= fold.train_end


def eval_mask(dates: pd.Series, fold: Fold) -> pd.Series:
    return dates.between(fold.test_start, fold.test_end)


def lock_mask(dates: pd.Series, split: Split) -> pd.Series:
    return dates >= split.lock_start


def development(panel: pd.DataFrame, split: Split) -> pd.DataFrame:
    """Seules lignes que l'on a le droit de regarder : jusqu'à `dev_end`. Toute analyse part d'ici."""
    return panel[panel["date"] <= split.dev_end]
