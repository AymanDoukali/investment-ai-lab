"""Tests du découpage walk-forward et de l'IC. Données SYNTHÉTIQUES écrites à la main, jamais utilisées pour un résultat."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ialab.config import FeaturesConfig, ValidationConfig
from ialab.validation.metrics import daily_ic, icir, newey_west_t
from ialab.validation.splits import exit_date, lock_mask, make_split, eval_mask, train_mask

FC = FeaturesConfig(horizons=[5], entry_lag=1, momentum_window=252, momentum_skip=21, reversal_window=5,
                    vol_window=20, panel_path=Path("unused"))
VC = ValidationConfig(lock_start="2022-10-24", first_test_year=2020, min_stocks_per_day=3, nw_lag=5)
CAL = pd.bdate_range("2018-01-01", "2023-03-31")


def test_purge_no_train_target_overlaps_test_and_lock():
    sp = make_split(CAL, "2018-01-01", FC, VC)
    assert sp.offset == 6 and [f.name for f in sp.folds] == ["2020", "2021", "2022"]
    for f in sp.folds:
        # la sortie de la dernière ligne d'entraînement tombe au plus tard le premier jour de test...
        assert exit_date(CAL, f.train_end, sp.offset) <= f.test_start
        # ...et c'est la dernière séance possible : la suivante déborderait sur le test
        nxt = CAL[CAL.get_loc(f.train_end) + 1]
        assert exit_date(CAL, nxt, sp.offset) > f.test_start
    # même règle entre le développement et la période sous clé
    assert exit_date(CAL, sp.dev_end, sp.offset) <= sp.lock_start
    assert exit_date(CAL, CAL[CAL.get_loc(sp.dev_end) + 1], sp.offset) > sp.lock_start


def test_folds_are_consecutive_and_never_touch_the_lock():
    sp = make_split(CAL, "2018-01-01", FC, VC)
    for a, b in zip(sp.folds, sp.folds[1:]):
        assert CAL[CAL.get_loc(a.test_end) + 1] == b.test_start  # tests contigus, sans trou ni recouvrement
    assert sp.folds[-1].test_end == sp.dev_end < sp.lock_start
    dates = pd.Series(CAL)
    for f in sp.folds:
        assert not (train_mask(dates, f) & lock_mask(dates, sp)).any()
        assert not (eval_mask(dates, f) & lock_mask(dates, sp)).any()
        assert not (train_mask(dates, f) & eval_mask(dates, f)).any()


def test_split_rejects_inconsistent_dates():
    with pytest.raises(ValueError):  # pas assez de développement avant la clé
        make_split(CAL, "2018-01-01", FC, ValidationConfig("2018-01-10", 2020, 3, 5))
    with pytest.raises(ValueError):  # premier pli sans entraînement
        make_split(CAL, "2018-01-01", FC, ValidationConfig("2022-10-24", 2018, 3, 5))


def _frame(rows):
    return pd.DataFrame(rows, columns=["date", "pred", "ret"]).assign(date=lambda d: pd.to_datetime(d["date"]))


def test_ic_known_answers():
    rows = ([("2020-01-01", p, r) for p, r in zip([1, 2, 3], [1, 2, 3])]  # corrélation parfaite
            + [("2020-01-02", p, r) for p, r in zip([1, 2, 3], [3, 2, 1])]  # inverse
            + [("2020-01-03", p, r) for p, r in zip([1, 2, 3], [1, 2, 100])])  # même ordre, valeurs extrêmes
    df = _frame(rows)
    ic = daily_ic(df, "pred", "ret", "pearson", min_stocks=3)
    rk = daily_ic(df, "pred", "ret", "spearman", min_stocks=3)
    assert ic.iloc[0] == pytest.approx(1.0) and ic.iloc[1] == pytest.approx(-1.0) and ic.iloc[2] < 1.0
    assert rk.tolist() == pytest.approx([1.0, -1.0, 1.0])  # le rang ignore l'amplitude
    assert icir(pd.Series([0.1, 0.3])) == pytest.approx(0.2 / np.std([0.1, 0.3], ddof=1))


def test_ic_skips_days_with_too_few_stocks_and_nans():
    df = _frame([("2020-01-01", 1, 1), ("2020-01-01", 2, 2),  # 2 titres : sous le seuil de 3
                 ("2020-01-02", 1, 1), ("2020-01-02", 2, 2), ("2020-01-02", 3, 3), ("2020-01-02", 4, np.nan)])
    ic = daily_ic(df, "pred", "ret", min_stocks=3)
    assert ic.index.tolist() == [pd.Timestamp("2020-01-02")]  # la ligne à NaN ne compte pas dans le jour


def test_newey_west_corrects_overlap():
    rng = np.random.default_rng(1)
    base = rng.normal(size=60)
    x = pd.Series(np.repeat(base, 6) + 0.2)  # chaque valeur répétée 6 fois : fortement autocorrélé
    assert newey_west_t(x, 0) == pytest.approx(x.mean() / (x.std(ddof=0) / np.sqrt(len(x))))  # lag 0 = t classique
    assert abs(newey_west_t(x, 5)) < abs(newey_west_t(x, 0))  # la correction réduit la significativité apparente
