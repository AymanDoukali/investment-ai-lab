"""Tests de l'extension de l'univers par C et de la mesure de couverture.

Données SYNTHÉTIQUES, écrites à la main pour des réponses connues. Jamais utilisées pour un résultat.
"""
import pandas as pd
import pytest

from ialab.data.universe_prices import to_yahoo
from ialab.universe.coverage import coverage_by_group, coverage_by_ticker, member_days, trading_calendar
from ialab.universe.membership import extend_with_intervals, members_at


def snaps(rows):
    return pd.Series({pd.Timestamp(d): frozenset(t.split(",")) for d, t in rows}, name="tickers").sort_index()


def intervals(rows):
    """rows: (symbol, opt_in, opt_out ou None)."""
    return pd.DataFrame({"symbol": [r[0] for r in rows], "name": "x",
                         "opt-in": pd.to_datetime([r[1] for r in rows]),
                         "opt-out": pd.to_datetime([r[2] for r in rows])})


def test_extend_applies_c_events_after_last_date_only():
    a = snaps([("2020-01-02", "A,B,C")])
    iv = intervals([("A", "2000-01-01", None), ("B", "2000-01-01", "2020-03-01"),   # B sort le 03-01
                    ("C", "2000-01-01", None), ("D", "2020-04-01", None),            # D entre le 04-01
                    ("Z", "1990-01-01", "2019-01-01")])                              # ancien événement : ignoré
    out = extend_with_intervals(a, iv, "2020-06-01")
    assert members_at(out, "2020-02-29") == {"A", "B", "C"}
    assert members_at(out, "2020-03-01") == {"A", "C"}
    assert members_at(out, "2020-04-01") == {"A", "C", "D"}
    assert members_at(out, "2020-06-01") == {"A", "C", "D"}
    with pytest.raises(ValueError):  # au-delà de `end` : composition inconnue
        members_at(out, "2020-06-02")


def test_extend_refuses_inconsistent_events():
    a = snaps([("2020-01-02", "A,B")])
    with pytest.raises(ValueError):  # C fait sortir X, que A ne contient pas : deux noms pour un titre ?
        extend_with_intervals(a, intervals([("X", "2000-01-01", "2020-03-01")]), "2020-06-01")
    with pytest.raises(ValueError):  # C fait entrer A, déjà présent
        extend_with_intervals(a, intervals([("A", "2020-03-01", None)]), "2020-06-01")


def test_extend_is_noop_when_end_not_after_last():
    a = snaps([("2020-01-02", "A")])
    assert extend_with_intervals(a, intervals([("A", "2000-01-01", None)]), "2020-01-02") is a


def test_to_yahoo_converts_class_share_dot():
    assert to_yahoo("BRK.B") == "BRK-B" and to_yahoo("AAPL") == "AAPL"


def test_coverage_known_answer():
    # Jours : 01, 02, 03. A (toujours membre, prix tous les jours), B (sort le 03, prix le 01 seulement),
    # AAPL sert de calendrier.
    s = snaps([("2020-01-01", "AAPL,A,B"), ("2020-01-03", "AAPL,A")])
    rows = [("2020-01-01", "AAPL"), ("2020-01-02", "AAPL"), ("2020-01-03", "AAPL"),
            ("2020-01-01", "A"), ("2020-01-02", "A"), ("2020-01-03", "A"), ("2020-01-01", "B")]
    prices = pd.DataFrame(rows, columns=["date", "ticker"])
    prices["date"] = pd.to_datetime(prices["date"])
    prices["adj_close"] = 1.0
    cal = trading_calendar(prices, "AAPL", "2020-01-01", "2020-01-03")
    assert len(cal) == 3
    md = member_days(s, cal, prices)
    assert len(md) == 3 + 3 + 2  # AAPL 3 jours, A 3 jours, B 2 jours (membre les 01 et 02, sorti le 03)
    per = coverage_by_ticker(md, still_member=frozenset({"AAPL", "A"}))
    assert per.loc["B", ["member_days", "priced_days", "missing_days"]].tolist() == [2, 1, 1]
    assert per.loc["A", "missing_days"] == 0 and per.loc["B", "group"] == "2020"
    grp = coverage_by_group(per)
    assert grp.loc["2020", "share_missing"] == pytest.approx(0.5)
    assert grp.loc["membre à la fin", "share_missing"] == 0
    assert grp.loc["2020", "tickers_without_any_price"] == 0


def test_ticker_with_no_price_counts_as_fully_missing():
    s = snaps([("2020-01-01", "AAPL,GONE"), ("2020-01-02", "AAPL,GONE")])  # connu jusqu'au 02
    prices = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-02"]), "ticker": "AAPL", "adj_close": 1.0})
    cal = trading_calendar(prices, "AAPL", "2020-01-01", "2020-01-02")
    per = coverage_by_ticker(member_days(s, cal, prices), still_member=frozenset({"AAPL", "GONE"}))
    assert per.loc["GONE", "priced_days"] == 0 and per.loc["GONE", "missing_days"] == 2
    assert coverage_by_group(per).loc["membre à la fin", "tickers_without_any_price"] == 1
