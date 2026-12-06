"""Tests de la table d'alias. Données SYNTHÉTIQUES écrites à la main (jamais utilisées pour un résultat)."""
import pandas as pd
import pytest

from ialab.universe.aliases import COLUMNS, apply_aliases, propose_chain_aliases, propose_event_aliases

D = pd.Timestamp


def alias(ticker, sym, a, b, status="verified"):
    return pd.DataFrame([(ticker, sym, D(a), D(b), "t", status, "")], columns=COLUMNS)


def days(ticker, dates, priced=True):
    return pd.DataFrame({"date": pd.to_datetime(dates), "ticker": ticker, "has_price": priced})


def test_apply_aliases_maps_only_inside_window_and_only_verified():
    md = days("OLD", ["2020-01-01", "2020-01-02", "2020-01-03"])
    out = apply_aliases(md, alias("OLD", "NEW", "2020-01-01", "2020-01-02"))
    assert out["ticker"].tolist() == ["NEW", "NEW", "OLD"]
    assert apply_aliases(md, alias("OLD", "NEW", "2020-01-01", "2020-01-03", "proposed"))["ticker"].eq("OLD").all()


def test_apply_aliases_refuses_overlap():
    md = pd.concat([days("OLD", ["2020-01-01"]), days("NEW", ["2020-01-01"])])
    with pytest.raises(ValueError):  # même jour, deux membres → ce n'est pas un renommage
        apply_aliases(md, alias("OLD", "NEW", "2020-01-01", "2020-01-01"))


def test_a_duplicate_alias_keeps_one_member_day_when_both_listed():
    # OLD seul le 01-01, puis OLD et NEW listés ensemble les 01-02 et 01-03 (même société comptée deux fois)
    md = pd.concat([days("OLD", ["2020-01-01", "2020-01-02", "2020-01-03"]), days("NEW", ["2020-01-02", "2020-01-03", "2020-01-06"])])
    al = alias("OLD", "NEW", "2020-01-01", "2020-01-03")
    al["source"] = "a_duplicate"
    out = apply_aliases(md, al)
    assert out["ticker"].eq("NEW").all() and out["date"].is_unique and len(out) == 4
    with pytest.raises(ValueError):  # même cas sans le statut a_duplicate : toujours refusé
        apply_aliases(md, alias("OLD", "NEW", "2020-01-01", "2020-01-03"))


def _event(old, new, date):
    return pd.DataFrame({"event_type": ["ticker_change"], "old_symbol": [old], "new_symbol": [new],
                         "event_date": [D(date)]})


def _prices(sym, start):
    return pd.DataFrame({"date": pd.to_datetime([start]), "ticker": sym})


def test_event_alias_accepts_rename_even_if_c_date_is_late_when_a_hands_over():
    md = pd.concat([days("OLD", ["2020-01-01", "2020-01-02"], priced=False), days("NEW", ["2020-01-03", "2020-02-01"]),
                    days("OTHER", ["2020-01-01", "2020-02-01"])])
    px = pd.concat([_prices("NEW", "2019-01-01"), _prices("OTHER", "2019-01-01")])
    out = propose_event_aliases(_event("OLD", "NEW", "2020-03-01"), md, px)  # C date le renommage 2 mois trop tard
    assert out["status"].tolist() == ["verified"]


def test_event_alias_rejects_overlap_and_missing_prices():
    md = pd.concat([days("OLD", ["2020-01-01", "2020-01-02"]), days("NEW", ["2020-01-02"])])
    px = _prices("NEW", "2019-01-01")
    assert propose_event_aliases(_event("OLD", "NEW", "2020-01-02"), md, px)["status"].tolist() == ["rejected"]
    md2 = days("OLD", ["2020-01-01", "2020-01-02"])
    assert propose_event_aliases(_event("OLD", "NEW", "2020-01-02"), md2, _prices("OTHER", "2019-01-01"))[
        "status"].tolist() == ["rejected"]


def _chain(a_in, c_in):
    """X membre du 01-02 au 01-03 (sans prix), Y entre le 01-06 ; C : Y a UN intervalle commençant à c_in."""
    snaps = pd.Series({D(d): frozenset(t.split(",")) for d, t in
                       [("2020-01-02", "X,Z"), ("2020-01-06", "Y,Z")]}).sort_index()
    cal = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    md = pd.concat([days("X", cal[:2], priced=False), days("Y", cal[2:]), days("Z", cal)])
    iv = pd.DataFrame({"symbol": ["Y"], "name": ["y"], "opt-in": [D(c_in)], "opt-out": [pd.NaT]})
    px = pd.concat([_prices("Y", "2019-01-01"), _prices("Z", "2019-01-01")])
    return snaps, iv, md, px, cal


def test_chain_truncated_entry_is_only_proposed(monkeypatch):
    # entrée d'A tronquée (= 1er snapshot) : preuve faible → proposed
    import ialab.universe.aliases as al
    snaps, iv, md, px, cal = _chain("2020-01-02", "2000-01-01")
    monkeypatch.setattr(al, "membership_intervals", lambda s: pd.DataFrame(
        {"ticker": ["X", "Y", "Z"], "a_in": [D("2020-01-02"), D("2020-01-06"), D("2020-01-02")],
         "a_out": [D("2020-01-06"), pd.NaT, pd.NaT]}))
    out = propose_chain_aliases(snaps, iv, md, px, cal, skip=set())
    assert out[["ticker", "price_symbol", "status"]].values.tolist() == [["X", "Y", "proposed"]]


def test_chain_exact_entry_matching_c_is_verified(monkeypatch):
    import ialab.universe.aliases as al
    snaps, iv, md, px, cal = _chain("2019-06-03", "2019-06-03")
    monkeypatch.setattr(al, "membership_intervals", lambda s: pd.DataFrame(
        {"ticker": ["X", "Y", "Z"], "a_in": [D("2019-06-03"), D("2020-01-06"), D("2020-01-02")],
         "a_out": [D("2020-01-06"), pd.NaT, pd.NaT]}))
    out = propose_chain_aliases(snaps, iv, md, px, cal, skip=set())
    assert out["status"].tolist() == ["verified"]
