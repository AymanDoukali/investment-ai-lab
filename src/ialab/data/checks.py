"""Contrôles de qualité des prix. Ils rapportent les problèmes ; ils ne corrigent rien en silence."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ialab.data.prices import PRICE_COLUMNS


@dataclass
class PriceReport:
    n_rows: int
    n_tickers: int
    duplicates: int
    future_dates: int
    nan_prices: int
    non_positive_prices: int
    high_below_low: int
    jumps: pd.DataFrame = field(repr=False)  # lignes (ticker, date, ret) au-delà du seuil
    longest_gap_days: pd.Series = field(repr=False)  # par ticker, en jours calendaires

    def problems(self) -> dict[str, int]:
        """Compteurs des problèmes non nuls (vide = rien à signaler)."""
        counts = {
            "duplicates": self.duplicates, "future_dates": self.future_dates,
            "nan_prices": self.nan_prices, "non_positive_prices": self.non_positive_prices,
            "high_below_low": self.high_below_low, "jumps": len(self.jumps),
        }
        return {k: v for k, v in counts.items() if v}


def run_checks(
    df: pd.DataFrame, max_daily_move: float, today: pd.Timestamp | None = None,
    jump_col: str = "adj_close",
) -> PriceReport:
    today = (today or pd.Timestamp.today()).normalize()
    df = df.sort_values(["ticker", "date"], kind="stable")

    # Rendement calculé tick par tick DANS chaque ticker : le premier jour d'un ticker n'est
    # jamais comparé à la dernière ligne d'un autre (sinon faux saut, ou saut masqué).
    ret = df.groupby("ticker")[jump_col].pct_change()
    big = ret.abs() > max_daily_move
    jumps = df.loc[big, ["ticker", "date"]].copy()
    jumps["ret"] = ret[big]

    gaps = df.groupby("ticker")["date"].apply(lambda s: s.diff().dt.days.max())

    return PriceReport(
        n_rows=len(df),
        n_tickers=df["ticker"].nunique(),
        duplicates=int(df.duplicated(["ticker", "date"]).sum()),
        future_dates=int((df["date"] > today).sum()),
        nan_prices=int(df[PRICE_COLUMNS].isna().any(axis=1).sum()),
        non_positive_prices=int((df[PRICE_COLUMNS] <= 0).any(axis=1).sum()),
        high_below_low=int((df["high"] < df["low"]).sum()),
        jumps=jumps.reset_index(drop=True),
        longest_gap_days=gaps,
    )
