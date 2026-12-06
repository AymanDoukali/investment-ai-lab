"""Panel (date, ticker) : variables de référence et cible, point-in-time (D13).

Convention de dates : le signal d'un jour t n'utilise que des prix ≤ t. L'entrée se fait à la clôture
t + entry_lag, la cible est le rendement de cette clôture à la clôture t + entry_lag + h (h en séances).
Aucun prix manquant n'est comblé : une cible ou une variable sans prix reste vide.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ialab.config import Config, FeaturesConfig

FEATURES = ["mom", "rev", "vol"]


def wide_prices(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Prix ajustés, séances en lignes, tickers en colonnes. Un prix absent reste NaN (jamais de report)."""
    if not (calendar.is_monotonic_increasing and calendar.is_unique):
        raise ValueError("Le calendrier doit être trié et sans doublon")
    w = prices.pivot(index="date", columns="ticker", values="adj_close").reindex(calendar)
    if (w <= 0).any().any():
        raise ValueError("Prix ajusté nul ou négatif")
    return w


def forward_returns(adj: pd.DataFrame, horizon: int, lag: int) -> pd.DataFrame:
    """Rendement de la clôture t+lag à la clôture t+lag+horizon, rangé à la ligne t (décalage en séances)."""
    return adj.shift(-(lag + horizon)) / adj.shift(-lag) - 1


def baseline_features(adj: pd.DataFrame, fc: FeaturesConfig) -> dict[str, pd.DataFrame]:
    """Variables de référence à la clôture t, calculées uniquement avec des prix ≤ t."""
    daily = adj.pct_change(fill_method=None)
    return {
        # momentum 12 mois hors dernier mois : rendement de t-252 à t-21 (évite l'effet de retournement court terme)
        "mom": adj.shift(fc.momentum_skip) / adj.shift(fc.momentum_window) - 1,
        "rev": adj / adj.shift(fc.reversal_window) - 1,
        "vol": daily.rolling(fc.vol_window, min_periods=fc.vol_window).std(),
    }


def _take(wide: pd.DataFrame, md: pd.DataFrame) -> np.ndarray:
    """Valeur de `wide` pour chaque ligne (date, ticker) de `md` ; NaN si le ticker n'a aucun prix."""
    rows = wide.index.get_indexer(md["date"])
    cols = wide.columns.get_indexer(md["ticker"])
    if (rows < 0).any():
        raise ValueError("Date du panel absente du calendrier")
    out = np.full(len(md), np.nan)
    ok = cols >= 0
    out[ok] = wide.to_numpy()[rows[ok], cols[ok]]
    return out


def build_panel(md: pd.DataFrame, prices: pd.DataFrame, calendar: pd.DatetimeIndex, fc: FeaturesConfig) -> pd.DataFrame:
    """Une ligne par jour-membre. `calendar` doit couvrir l'historique avant et les séances après `md`.

    Les rangs sont calculés par jour, entre les membres du jour ayant une valeur : ils n'utilisent que
    l'information du jour (pas de normalisation sur le temps, donc pas de fuite).
    """
    adj = wide_prices(prices, calendar)
    # D14 (option B) : un prix à volume nul (prix figé, symbole réutilisé) est traité comme manquant partout :
    # variables qui l'utilisent, entrée ou sortie de cible, et ligne du jour. Le volume du jour est connu à la clôture.
    vol = prices.pivot(index="date", columns="ticker", values="volume").reindex(calendar)
    adj = adj.mask(vol == 0)
    panel = md[["date", "ticker", "has_price"]].reset_index(drop=True)
    for name, w in baseline_features(adj, fc).items():
        panel[name] = _take(w, panel)
    panel["zero_volume"] = _take(vol, panel) == 0  # trace des jours écartés
    panel["has_price"] = panel["has_price"] & ~panel["zero_volume"]  # « prix utilisable » : présent ET volume non nul
    for h in fc.horizons:
        panel[f"fwd_ret_{h}"] = _take(forward_returns(adj, h, fc.entry_lag), panel)
    # Un titre sans prix le jour t ne peut pas être classé ce jour-là, même si t-21 ou t+6 ont un prix.
    raw = FEATURES + [f"fwd_ret_{h}" for h in fc.horizons]
    panel.loc[~panel["has_price"], raw] = np.nan
    day = panel.groupby("date")
    for col in FEATURES + [f"fwd_ret_{h}" for h in fc.horizons]:
        rank = day[col].rank(pct=True)  # (0, 1], NaN exclus du classement
        panel[col.replace("fwd_ret_", "target_") if col.startswith("fwd_ret_") else f"{col}_rank"] = rank
    if panel.duplicated(["date", "ticker"]).any():
        raise ValueError("Doublon (date, ticker) dans le panel")
    return panel


def exclusion_report(panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Par année : jours-membres, et pourquoi la cible est vide (aucun prix ce jour-là, ou prix d'entrée/sortie absent)."""
    t = panel[f"target_{horizon}"]
    year = panel["date"].dt.year
    g = pd.DataFrame({
        "jours-membres": panel.groupby(year).size(),
        "sans prix ce jour": (~panel["has_price"]).groupby(year).sum(),
        "cible vide (prix présent)": (panel["has_price"] & t.isna()).groupby(year).sum(),
        "variables vides (prix présent)": (panel["has_price"] & panel[FEATURES].isna().any(axis=1)).groupby(year).sum(),
        "prix écartés (volume nul)": panel["zero_volume"].groupby(year).sum(),
    })
    g["cible disponible (%)"] = 100 * (1 - (g["sans prix ce jour"] + g["cible vide (prix présent)"]) / g["jours-membres"])
    return g


def make_features_fixture(cfg: Config, prices: pd.DataFrame) -> Path:
    """Extrait RÉEL des prix de quelques titres, assez long pour un momentum à 12 mois."""
    fx = cfg.fixture
    keep = prices["ticker"].isin(fx.features_tickers) & prices["date"].between(fx.features_start, fx.features_end)
    fx.features_prices_path.parent.mkdir(parents=True, exist_ok=True)
    prices[keep].reset_index(drop=True).to_parquet(fx.features_prices_path, index=False)
    return fx.features_prices_path


def build_full_panel(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Panel complet depuis les téléchargements locaux (aucun réseau). Renvoie (panel, prix, calendrier complet)."""
    from ialab.universe.aliases import load_aliases
    from ialab.universe.coverage import build_snapshots, load_universe_prices, member_days, trading_calendar
    from ialab.universe.membership import latest_raw

    prices, _ = load_universe_prices(cfg)
    snaps, _ = build_snapshots(latest_raw(cfg, "fja05680_sp500_historical"),
                               latest_raw(cfg, "unliftedq_sp500_history"), cfg.universe.end)
    full = trading_calendar(prices, cfg.universe.reference_ticker, cfg.universe.prices_start, prices["date"].max())
    cal = full[(full >= cfg.universe.start) & (full <= cfg.universe.end)]
    md = member_days(snaps, cal, prices, load_aliases(cfg.universe.aliases_path))
    return build_panel(md, prices, full, cfg.features), prices, full


def build_fixture_panel(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Même chose sur les extraits réels de la fixture (quelques titres, 2022-01 → 2023-06)."""
    from ialab.universe.coverage import build_snapshots, member_days, trading_calendar

    fx = cfg.fixture
    prices = pd.read_parquet(fx.features_prices_path)
    snaps, _ = build_snapshots(fx.universe_a_path, fx.universe_c_path, fx.universe_end)
    full = trading_calendar(prices, cfg.universe.reference_ticker, fx.features_start, fx.features_end)
    cal = full[(full >= fx.panel_start) & (full <= fx.panel_end)]
    md = member_days(snaps, cal, prices)
    md = md[md["ticker"].isin(fx.features_tickers)].reset_index(drop=True)
    return build_panel(md, prices, full, cfg.features), prices, full


def _main() -> None:
    """`uv run python -m ialab.features.panel` : construit et enregistre le panel complet (calcul local)."""
    from ialab.config import load_config

    cfg = load_config()
    panel, _, _ = build_full_panel(cfg)
    cfg.features.panel_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(cfg.features.panel_path, index=False)
    print(cfg.features.panel_path, len(panel), "lignes")


if __name__ == "__main__":
    _main()
