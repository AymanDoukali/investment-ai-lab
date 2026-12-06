"""Tests de la logique de prix.

ATTENTION : les données ci-dessous sont SYNTHÉTIQUES, écrites à la main pour des cas dont on
connaît la réponse. Elles ne servent qu'à tester le code, jamais à produire un résultat.
"""
import pandas as pd
import pytest

from ialab.config import load_config
from ialab.data.checks import run_checks
from ialab.data.prices import COLUMNS, load_prices, validate_schema


def make_df(rows):
    """rows: (date, ticker, adj_close). Les autres prix sont cohérents (= adj_close)."""
    df = pd.DataFrame(rows, columns=["date", "ticker", "adj_close"])
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open", "high", "low", "close"]:
        df[c] = df["adj_close"].astype("float64")
    df["adj_close"] = df["adj_close"].astype("float64")
    df["volume"] = 1000
    return df[COLUMNS]


def test_schema_ok_and_rejects_missing_column_and_tz():
    df = make_df([("2024-01-02", "A", 10.0)])
    validate_schema(df)
    with pytest.raises(ValueError):
        validate_schema(df.drop(columns=["volume"]))
    tz = df.copy()
    tz["date"] = tz["date"].dt.tz_localize("America/New_York")
    with pytest.raises(ValueError):
        validate_schema(tz)


def test_jump_threshold_known_answer():
    # 100 -> 40 = -60 % (signalé) ; 100 -> 60 = -40 % (toléré avec seuil 0,5).
    df = make_df([
        ("2024-01-02", "A", 100.0), ("2024-01-03", "A", 40.0),
        ("2024-01-02", "B", 100.0), ("2024-01-03", "B", 60.0),
    ])
    rep = run_checks(df, max_daily_move=0.5, today=pd.Timestamp("2024-02-01"))
    assert list(rep.jumps["ticker"]) == ["A"]
    assert rep.jumps["ret"].iloc[0] == pytest.approx(-0.6)


def test_no_jump_computed_across_tickers():
    # A finit à 100 et B commence à 1000 : sans groupby on verrait un faux +900 %.
    df = make_df([
        ("2024-01-02", "A", 100.0), ("2024-01-03", "A", 101.0),
        ("2024-01-02", "B", 1000.0), ("2024-01-03", "B", 1001.0),
    ])
    rep = run_checks(df, max_daily_move=0.5, today=pd.Timestamp("2024-02-01"))
    assert len(rep.jumps) == 0 and rep.problems() == {}


def test_detects_duplicates_future_dates_and_bad_prices():
    df = make_df([
        ("2024-01-02", "A", 10.0), ("2024-01-02", "A", 10.0),  # doublon
        ("2024-03-01", "A", 11.0),                              # après "aujourd'hui"
        ("2024-01-03", "B", -1.0),                              # prix négatif
    ])
    df.loc[3, ["high", "low"]] = [1.0, 2.0]                     # high < low
    rep = run_checks(df, max_daily_move=0.5, today=pd.Timestamp("2024-02-01"))
    assert rep.duplicates == 1
    assert rep.future_dates == 1
    assert rep.non_positive_prices == 1
    assert rep.high_below_low == 1


def test_parquet_roundtrip_is_sorted(tmp_path):
    df = make_df([("2024-01-02", "B", 2.0), ("2024-01-03", "A", 1.0), ("2024-01-02", "A", 1.0)])
    f = tmp_path / "p.parquet"
    df.to_parquet(f, index=False)
    out = load_prices(f)
    assert list(out["ticker"]) == ["A", "A", "B"]
    # trié par (ticker, date) : les dates de A sont croissantes, même si B recommence à 01-02
    assert list(out["date"].dt.strftime("%m-%d")) == ["01-02", "01-03", "01-02"]


def test_config_loads_and_has_expected_keys():
    cfg = load_config()
    assert cfg.prices.tickers and cfg.checks.max_daily_move > 0
    assert set(cfg.fixture.tickers) <= set(cfg.prices.tickers)
