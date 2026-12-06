"""Téléchargement des prix de tous les membres de l'univers, ticker par ticker (run réel, réseau Yahoo).

Pourquoi ticker par ticker (et pas `yf.download` groupé) : `yf.download` ne renvoie pas les erreurs par
ticker, il ne fait que les journaliser. Or il faut distinguer « Yahoo n'a pas ce titre » (information :
c'est le biais du survivant) de « Yahoo m'a bloqué » (accident : il faut s'arrêter, pas compter ça comme
un manque). Chaque ticker reçoit un statut, rien n'est ignoré en silence.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ialab.config import Config
from ialab.data.prices import COLUMNS, PRICE_COLUMNS, _YF_RENAME, validate_schema

_RATE_LIMIT_WAIT_S = 60
_RETRIES = 2


def to_yahoo(ticker: str) -> str:
    """BRK.B -> BRK-B. Vérifié le 2026-12-06 : BRK-B et BF-B répondent, BRK.B échoue."""
    return ticker.replace(".", "-")


def _fetch_one(yf, sym: str, start: str, end: str) -> tuple[str, pd.DataFrame | None, str]:
    """Renvoie (statut, données ou None, détail). Statuts : ok, no_data, error. Bloque sur rate limit."""
    from yfinance.exceptions import YFRateLimitError, YFTickerMissingError

    for attempt in range(_RETRIES + 1):
        try:
            df = yf.Ticker(sym).history(start=start, end=end, interval="1d", auto_adjust=False, actions=False)
            if df is None or df.empty:
                return "no_data", None, "DataFrame vide"
            return "ok", df, ""
        except YFRateLimitError:
            if attempt == _RETRIES:
                raise  # trois blocages d'affilée : on s'arrête, on ne compte pas ça comme « pas de données »
            time.sleep(_RATE_LIMIT_WAIT_S)
        except YFTickerMissingError as e:  # YFPricesMissingError et YFTzMissingError : Yahoo ne connaît pas ce titre
            return "no_data", None, f"{type(e).__name__}: {str(e)[:120]}"
        except Exception as e:  # réseau, délai dépassé... : réessayer, puis noter l'échec
            if attempt == _RETRIES:
                return "error", None, f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(2)
    raise AssertionError("inatteignable")


def download_universe_prices(cfg: Config, tickers: list[str], tag: str = "") -> Path:
    """RUN RÉEL. Écrit prix (format standard), statuts par ticker et métadonnées. N'écrase rien.

    `tag` (ex. « extra ») distingue un complément du téléchargement principal ; les deux sont
    relus ensemble par `load_universe_prices`.
    """
    import yfinance as yf
    from yfinance.config import YfConfig

    YfConfig.debug.hide_exceptions = False  # exceptions typées plutôt que DataFrames vides silencieux
    u, p = cfg.universe, cfg.prices
    u.prices_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    out = u.prices_dir / f"yfinance_universe_{tag + '_' if tag else ''}{stamp}.parquet"
    if out.exists():
        raise FileExistsError(f"{out} existe déjà : on n'écrase pas des données brutes")

    t0, frames, status = time.time(), [], []
    for i, tk in enumerate(tickers, 1):
        sym = to_yahoo(tk)
        st, df, detail = _fetch_one(yf, sym, u.prices_start, p.end)
        row = {"ticker": tk, "yahoo_ticker": sym, "status": st, "detail": detail,
               "n_rows": 0, "first_date": pd.NaT, "last_date": pd.NaT}
        if df is not None:
            df = df.rename(columns=_YF_RENAME)
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df = df.rename_axis("date").reset_index().assign(ticker=tk)[COLUMNS]
            for col in PRICE_COLUMNS:
                df[col] = df[col].astype("float64")
            frames.append(df)
            row.update(n_rows=len(df), first_date=df["date"].min(), last_date=df["date"].max())
        status.append(row)
        if i % 50 == 0 or i == len(tickers):
            print(f"{i}/{len(tickers)} tickers | {round(time.time() - t0)} s", flush=True)
        time.sleep(u.pause_seconds)

    if not frames:
        raise RuntimeError("Aucun ticker n'a renvoyé de prix : abandon (blocage Yahoo ?)")
    prices = pd.concat(frames, ignore_index=True)
    validate_schema(prices)
    status_df = pd.DataFrame(status)

    prices.to_parquet(out, index=False)
    status_df.to_parquet(out.with_name(out.stem + "_status.parquet"), index=False)
    import yfinance
    out.with_suffix(".json").write_text(json.dumps({
        "source": "yfinance", "yfinance_version": yfinance.__version__, "auto_adjust": False,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "start": u.prices_start, "end_exclusive_requested": p.end,
        "n_tickers_requested": len(tickers), "status_counts": status_df["status"].value_counts().to_dict(),
        "n_rows": len(prices), "seconds": round(time.time() - t0),
    }, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    from ialab.config import load_config
    from ialab.universe.membership import (
        ever_members, extend_with_intervals, latest_raw, load_intervals, load_snapshots,
    )

    cfg = load_config()
    snaps = extend_with_intervals(
        load_snapshots(latest_raw(cfg, "fja05680_sp500_historical")),
        load_intervals(latest_raw(cfg, "unliftedq_sp500_history")), cfg.universe.end)
    tickers = ever_members(snaps, cfg.universe.start, cfg.universe.end)
    print(f"{len(tickers)} tickers à télécharger")
    print(download_universe_prices(cfg, tickers))
