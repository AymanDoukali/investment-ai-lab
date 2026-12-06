"""Mesure du biais du survivant : quelle part des jours-membres n'a pas de prix ?

Unité de mesure = le *jour-membre* (un ticker, un jour où il est dans l'indice). Un ticker peut avoir
des prix sur une partie seulement de sa période d'appartenance (renommage, réutilisation du symbole,
radiation) : compter par ticker masquerait cela.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ialab.config import Config
from ialab.universe.aliases import apply_aliases, load_aliases
from ialab.universe.membership import ever_members, extend_with_intervals, load_intervals, load_snapshots, members_at


def trading_calendar(prices: pd.DataFrame, reference_ticker: str, start, end) -> pd.DatetimeIndex:
    """Séances de bourse = jours où le ticker de référence a un prix (aucun calendrier officiel installé)."""
    ref = prices.loc[prices["ticker"] == reference_ticker, "date"]
    if ref.empty:
        raise ValueError(f"Ticker de référence {reference_ticker} absent des prix")
    cal = pd.DatetimeIndex(sorted(ref.unique()))
    return cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]


def load_universe_prices(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tous les téléchargements bruts de prix de l'univers (principal + compléments), et leurs statuts."""
    files = [f for f in sorted(cfg.universe.prices_dir.glob("yfinance_universe_*.parquet"))
             if not f.stem.endswith("_status")]
    if not files:
        raise FileNotFoundError(f"Aucun téléchargement dans {cfg.universe.prices_dir}")
    prices = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    status = pd.concat([pd.read_parquet(f.with_name(f.stem + "_status.parquet")) for f in files], ignore_index=True)
    if prices.duplicated(["date", "ticker"]).any() or status["ticker"].duplicated().any():
        raise ValueError("Doublons entre téléchargements : un ticker a été téléchargé deux fois")
    return prices, status


def member_days(snaps: pd.Series, calendar: pd.DatetimeIndex, prices: pd.DataFrame,
                aliases: pd.DataFrame | None = None) -> pd.DataFrame:
    """Une ligne par (date, ticker) où le ticker est membre ; `has_price` = prix de clôture ajusté présent.

    Avec `aliases`, le ticker d'A est remplacé par le symbole de prix de la même société (alias `verified`).
    """
    priced = pd.MultiIndex.from_frame(prices.loc[prices["adj_close"].notna(), ["date", "ticker"]])
    parts = []
    for d in calendar:
        members = sorted(members_at(snaps, d))
        parts.append(pd.DataFrame({"date": d, "ticker": members}))
    md = pd.concat(parts, ignore_index=True)
    if aliases is not None:
        md = apply_aliases(md, aliases)
    md["has_price"] = pd.MultiIndex.from_frame(md[["date", "ticker"]]).isin(priced)
    return md


def coverage_by_ticker(md: pd.DataFrame, still_member: frozenset, status: pd.DataFrame | None = None) -> pd.DataFrame:
    """Par ticker : jours-membres, jours avec prix, première/dernière date membre, groupe de sortie."""
    g = md.groupby("ticker").agg(first_member=("date", "min"), last_member=("date", "max"),
                                 member_days=("has_price", "size"), priced_days=("has_price", "sum"))
    g["missing_days"] = g["member_days"] - g["priced_days"]
    g["group"] = [("membre à la fin" if t in still_member else str(d.year))
                  for t, d in zip(g.index, g["last_member"])]
    if status is not None:
        g = g.join(status.set_index("ticker")[["status", "detail"]])
    return g


def coverage_by_group(per_ticker: pd.DataFrame) -> pd.DataFrame:
    """Part de jours-membres sans prix, par année de sortie de l'indice (ou « membre à la fin »)."""
    t = per_ticker.groupby("group").agg(
        tickers=("member_days", "size"), member_days=("member_days", "sum"),
        priced_days=("priced_days", "sum"),
        tickers_without_any_price=("priced_days", lambda s: int((s == 0).sum())))
    t["share_missing"] = 1 - t["priced_days"] / t["member_days"]
    return t


def build_snapshots(a_path: Path, c_path: Path, end) -> tuple[pd.Series, pd.DataFrame]:
    """A prolongé par C jusqu'à `end` (option 2 de D9), et les intervalles de C pour le recoupement."""
    iv = load_intervals(c_path)
    return extend_with_intervals(load_snapshots(a_path), iv, end), iv


def make_coverage_fixture(cfg: Config, prices: pd.DataFrame, status: pd.DataFrame) -> list[Path]:
    """Extrait RÉEL : prix et statuts des titres membres sur la courte fenêtre de la fixture."""
    fx = cfg.fixture
    snaps, _ = build_snapshots(fx.universe_a_path, fx.universe_c_path, fx.universe_end)
    aliases = load_aliases(cfg.universe.aliases_path)
    # Les symboles de prix des alias sont inclus : sans eux, l'alias n'aurait aucun prix à montrer dans la fixture.
    tickers = (set(ever_members(snaps, fx.coverage_start, fx.coverage_end)) | {cfg.universe.reference_ticker}
               | set(aliases.loc[aliases["status"] == "verified", "price_symbol"]))
    keep = prices["ticker"].isin(tickers) & prices["date"].between(fx.coverage_start, fx.coverage_end)
    fx.coverage_prices_path.parent.mkdir(parents=True, exist_ok=True)
    prices[keep].reset_index(drop=True).to_parquet(fx.coverage_prices_path, index=False)
    status[status["ticker"].isin(tickers)].reset_index(drop=True).to_parquet(fx.coverage_status_path, index=False)
    return [fx.coverage_prices_path, fx.coverage_status_path]
