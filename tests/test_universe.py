"""Tests de l'appartenance à l'indice.

Les cas « synthétiques » sont écrits à la main pour des réponses connues, jamais pour un résultat.
Les derniers tests lisent l'extrait RÉEL de tests/fixtures/.
"""
import pandas as pd
import pytest

from ialab.config import load_config
from ialab.universe.membership import (
    compare_sources, ever_members, load_intervals, load_snapshots, members_at,
    members_at_intervals, membership_changes,
)


def snaps(rows):
    """rows: (date, 'A,B,C')."""
    return pd.Series(
        {pd.Timestamp(d): frozenset(t.split(",")) for d, t in rows}, name="tickers"
    ).sort_index()


S = snaps([("2020-01-02", "A,B"), ("2020-03-02", "A,B,C"), ("2020-06-01", "A,C")])


def test_carry_forward_and_effective_date():
    assert members_at(S, "2020-01-02") == {"A", "B"}      # le jour même : déjà en vigueur
    assert members_at(S, "2020-03-01") == {"A", "B"}      # veille de l'entrée de C : pas encore
    assert members_at(S, "2020-03-02") == {"A", "B", "C"}
    assert members_at(S, "2020-05-15") == {"A", "B", "C"}  # entre deux instantanés : on reporte
    assert members_at(S, "2020-06-01") == {"A", "C"}


def test_no_lookahead_when_future_snapshot_changes():
    # Modifier un instantané futur ne doit jamais changer la réponse à une date passée.
    S2 = S.copy()
    S2.loc[pd.Timestamp("2020-06-01")] = frozenset({"ZZZ"})
    assert members_at(S2, "2020-05-15") == members_at(S, "2020-05-15")


def test_outside_range_raises_instead_of_guessing():
    with pytest.raises(ValueError):
        members_at(S, "2019-12-31")
    with pytest.raises(ValueError):
        members_at(S, "2020-06-02")


def test_ever_members_includes_those_in_force_at_start():
    # B est membre au 2020-02-01 (en place avant `start`) puis sort : il doit être compté.
    assert ever_members(S, "2020-02-01", "2020-06-01") == ["A", "B", "C"]
    # Fenêtre sans entrant : seulement les membres en vigueur.
    assert ever_members(S, "2020-01-02", "2020-02-15") == ["A", "B"]


def test_membership_changes_skips_identical_rows():
    S3 = snaps([("2020-01-02", "A,B"), ("2020-01-03", "A,B"), ("2020-01-06", "A,C")])
    ch = membership_changes(S3)
    assert len(ch) == 1 and ch.iloc[0].tolist() == [pd.Timestamp("2020-01-06"), 1, 1]


def test_intervals_are_half_open():
    iv = pd.DataFrame({
        "symbol": ["A", "A", "B"],  # A est sorti puis revenu (symbole en double, comme dans C)
        "name": ["a", "a", "b"],
        "opt-in": pd.to_datetime(["2020-01-01", "2020-06-01", "2020-02-01"]),
        "opt-out": pd.to_datetime(["2020-03-01", None, "2020-04-01"]),
    })
    assert members_at_intervals(iv, "2020-02-29") == {"A", "B"}
    assert members_at_intervals(iv, "2020-03-01") == {"B"}       # opt-out : plus membre ce jour-là
    assert members_at_intervals(iv, "2020-04-01") == set()
    assert members_at_intervals(iv, "2020-06-01") == {"A"}       # retour de A


def test_compare_sources_known_answer():
    iv = pd.DataFrame({"symbol": ["A", "C"], "name": ["a", "c"],
                       "opt-in": pd.to_datetime(["2019-01-01", "2019-01-01"]), "opt-out": pd.NaT})
    out = compare_sources(S, iv, ["2020-01-02"])  # A = {A,B} ; C = {A,C}
    r = out.iloc[0]
    assert (r.n_a, r.n_c, r.both, r.a_only, r.c_only) == (2, 2, 1, 1, 1)
    assert r.jaccard == pytest.approx(1 / 3)


# ---------- extrait réel ----------

@pytest.fixture(scope="module")
def real():
    cfg = load_config()
    return cfg, load_snapshots(cfg.fixture.universe_a_path), load_intervals(cfg.fixture.universe_c_path)


def test_real_fixture_orders_of_magnitude(real):
    cfg, a, c = real
    m = members_at(a, "2024-01-02")
    assert 480 <= len(m) <= 520          # le S&P 500 compte environ 500 titres
    assert "AAPL" in m and "MSFT" in m
    assert a.index[0] <= pd.Timestamp(cfg.fixture.universe_start)  # instantané en vigueur au début inclus
    assert (compare_sources(a, c, ["2024-01-02"]).jaccard > 0.9).all()
