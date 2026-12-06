"""Appartenance au S&P 500 à une date (point-in-time), à partir des deux sources de D9.

Source A (principale) : un instantané complet des tickers par date.
Source C (recoupement) : des intervalles [opt-in, opt-out) par société.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ialab.config import Config


def latest_raw(cfg: Config, name: str) -> Path:
    """Dernier fichier brut téléchargé pour une entrée de `[[universe.files]]`."""
    files = sorted(cfg.universe.raw_dir.glob(f"{name}_*.csv"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier brut « {name} » dans {cfg.universe.raw_dir}")
    return files[-1]


# ---------- Source A : instantanés ----------

def load_snapshots(path: str | Path) -> pd.Series:
    """Série indexée par date (triée, sans doublon) ; valeur = frozenset des tickers de ce jour."""
    df = pd.read_csv(path, parse_dates=["date"])
    if list(df.columns) != ["date", "tickers"]:
        raise ValueError(f"Colonnes attendues ['date', 'tickers'], reçues {list(df.columns)}")
    if df["date"].duplicated().any() or not df["date"].is_monotonic_increasing:
        raise ValueError("Dates dupliquées ou non triées")
    snaps = df.set_index("date")["tickers"].map(lambda s: frozenset(t.strip() for t in s.split(",")))
    if snaps.map(lambda s: "" in s).any():
        raise ValueError("Ticker vide dans un instantané")
    return snaps


def members_at(snaps: pd.Series, date) -> frozenset:
    """Membres à `date` : le dernier instantané daté au plus tard de `date`. Jamais le futur.

    Lève une erreur hors de la plage couverte plutôt que de renvoyer une liste vide ou périmée
    (après le dernier instantané, on ne sait pas si l'indice a changé).
    """
    date = pd.Timestamp(date)
    if date < snaps.index[0]:
        raise ValueError(f"{date.date()} est avant le premier instantané ({snaps.index[0].date()})")
    if date > snaps.index[-1]:
        raise ValueError(f"{date.date()} est après le dernier instantané ({snaps.index[-1].date()}) : composition inconnue")
    return snaps.loc[:date].iloc[-1]


def ever_members(snaps: pd.Series, start, end) -> list[str]:
    """Tickers membres au moins un jour de [start, end] : ceux en place à `start`, plus tous les entrants."""
    first = members_at(snaps, start)
    members_at(snaps, end)  # valide la borne de fin
    inside = snaps.loc[pd.Timestamp(start):pd.Timestamp(end)]
    return sorted(first.union(*inside))


def membership_intervals(snaps: pd.Series) -> pd.DataFrame:
    """Un intervalle [a_in, a_out) par séjour d'un ticker dans l'indice (a_out vide = encore membre).

    Un ticker présent dès le premier instantané a une entrée *tronquée* : sa vraie entrée est
    antérieure au début des données d'A (voir `a_in == snaps.index[0]`).
    """
    open_since, rows, prev = {}, [], frozenset()
    for d, cur in snaps.items():
        for t in cur - prev:
            open_since[t] = d
        for t in prev - cur:
            rows.append((t, open_since.pop(t), d))
        prev = cur
    rows += [(t, d, pd.NaT) for t, d in open_since.items()]
    return pd.DataFrame(rows, columns=["ticker", "a_in", "a_out"])


def membership_changes(snaps: pd.Series) -> pd.DataFrame:
    """Entrées et sorties entre instantanés consécutifs qui diffèrent (colonnes : date, added, removed).

    Un changement de nom de ticker compte comme une sortie + une entrée (A ne relie pas les deux).
    """
    rows = []
    for prev, (date, cur) in zip(snaps.iloc[:-1], list(snaps.items())[1:]):
        if cur != prev:
            rows.append((date, len(cur - prev), len(prev - cur)))
    return pd.DataFrame(rows, columns=["date", "added", "removed"])


# ---------- Source C : intervalles ----------

def load_intervals(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["opt-in", "opt-out"])
    if list(df.columns) != ["symbol", "name", "opt-in", "opt-out"]:
        raise ValueError(f"Colonnes inattendues : {list(df.columns)}")
    if (df["opt-out"] < df["opt-in"]).any():
        raise ValueError("opt-out antérieur à opt-in")
    return df


def members_at_intervals(iv: pd.DataFrame, date) -> frozenset:
    """Membre si opt-in <= date < opt-out (opt-out vide = encore membre).

    Semi-ouvert : vérifié sur nos données, la date opt-out de C est le premier jour où A
    ne contient plus le ticker (83 sorties sur 94 à 0 jour d'écart depuis 2010).
    """
    date = pd.Timestamp(date)
    m = (iv["opt-in"] <= date) & (iv["opt-out"].isna() | (iv["opt-out"] > date))
    return frozenset(iv.loc[m, "symbol"])


def extend_with_intervals(snaps: pd.Series, iv: pd.DataFrame, end) -> pd.Series:
    """Prolonge A après sa dernière date avec les entrées/sorties de C, jusqu'à `end` (option 2 de D9).

    Chaque changement de C devient un instantané. Une dernière ligne à `end` déclare la composition
    connue jusque-là ; au-delà, `members_at` refuse toujours. Lève une erreur si un événement de C ne
    colle pas à la liste de A (sortie d'un ticker absent, entrée d'un ticker déjà là) : les deux
    sources ne nomment pas le même titre, et on ne contourne pas ça en silence.
    """
    last, end = snaps.index[-1], pd.Timestamp(end)
    if end <= last:
        return snaps
    ins = iv[(iv["opt-in"] > last) & (iv["opt-in"] <= end)]
    outs = iv[(iv["opt-out"] > last) & (iv["opt-out"] <= end)]
    cur, rows = snaps.iloc[-1], {}
    for d in sorted(set(ins["opt-in"]) | set(outs["opt-out"])):
        add = set(ins.loc[ins["opt-in"] == d, "symbol"])
        rem = set(outs.loc[outs["opt-out"] == d, "symbol"])
        if rem - cur or add & cur:
            raise ValueError(f"Événement de C incohérent avec A au {d.date()} : "
                             f"sorties absentes de A {sorted(rem - cur)}, entrées déjà présentes {sorted(add & cur)}")
        cur = frozenset((cur - rem) | add)
        rows[d] = cur
    rows[end] = cur
    return pd.concat([snaps, pd.Series(rows, name=snaps.name)])


# ---------- Recoupement A / C ----------

def compare_sources(snaps: pd.Series, iv: pd.DataFrame, dates) -> pd.DataFrame:
    """Taille des deux listes et des écarts à chaque date. Un accord ne prouve pas la vérité (D9)."""
    rows = []
    for d in dates:
        a, c = members_at(snaps, d), members_at_intervals(iv, d)
        rows.append((pd.Timestamp(d), len(a), len(c), len(a & c), len(a - c), len(c - a),
                     len(a & c) / len(a | c)))
    return pd.DataFrame(rows, columns=["date", "n_a", "n_c", "both", "a_only", "c_only", "jaccard"])


# ---------- Fixture ----------

def make_universe_fixture(cfg: Config) -> list[Path]:
    """Extrait RÉEL des fichiers bruts : fenêtre de A (avec l'instantané en vigueur au début) et C entier."""
    fx = cfg.fixture
    a_raw = latest_raw(cfg, "fja05680_sp500_historical")
    df = pd.read_csv(a_raw, parse_dates=["date"])
    start_row = df.loc[df["date"] <= fx.universe_start, "date"].max()  # l'instantané en vigueur à `start`
    keep = df[(df["date"] >= start_row) & (df["date"] <= fx.universe_end)]
    if keep.empty:
        raise RuntimeError("Fixture d'univers vide : vérifier les dates de la config")
    fx.universe_a_path.parent.mkdir(parents=True, exist_ok=True)
    keep.to_csv(fx.universe_a_path, index=False, date_format="%Y-%m-%d")
    fx.universe_c_path.write_bytes(latest_raw(cfg, "unliftedq_sp500_history").read_bytes())
    return [fx.universe_a_path, fx.universe_c_path]
