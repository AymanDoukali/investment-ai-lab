"""Téléchargement, stockage et chargement des prix quotidiens (format long, Parquet).

Schéma standard : une ligne par (date, ticker).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ialab.config import Config

COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close"]

_YF_RENAME = {
    "Open": "open", "High": "high", "Low": "low", "Close": "close",
    "Adj Close": "adj_close", "Volume": "volume",
}


def validate_schema(df: pd.DataFrame) -> None:
    """Lève ValueError si le schéma n'est pas le schéma standard."""
    if list(df.columns) != COLUMNS:
        raise ValueError(f"Colonnes attendues {COLUMNS}, reçues {list(df.columns)}")
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise ValueError("`date` doit être de type datetime")
    # Un fuseau horaire collé aux dates décale silencieusement les jours à l'alignement.
    if df["date"].dt.tz is not None:
        raise ValueError("`date` doit être sans fuseau horaire (tz-naive)")
    for col in PRICE_COLUMNS:
        if not pd.api.types.is_float_dtype(df[col]):
            raise ValueError(f"`{col}` doit être de type float")
    if not pd.api.types.is_numeric_dtype(df["volume"]):
        raise ValueError("`volume` doit être numérique")


def download_prices(cfg: Config) -> Path:
    """RUN RÉEL (appel réseau à Yahoo). Sauve les données brutes + un fichier de métadonnées.

    Ne remplace jamais un fichier existant : une date de téléchargement = un fichier.
    """
    import yfinance as yf  # import local : les tests n'ont pas besoin du réseau

    p = cfg.prices
    # auto_adjust=False : yfinance 1.8.0 ajuste par défaut (True) et ferait disparaître la
    # clôture non ajustée. On veut les deux colonnes Close et Adj Close, telles que reçues.
    wide = yf.download(
        p.tickers, start=p.start, end=p.end, interval="1d",
        auto_adjust=False, actions=False, group_by="column", multi_level_index=True,
        progress=False, threads=False,
    )
    if wide is None or wide.empty:
        raise RuntimeError("yfinance n'a renvoyé aucune donnée : téléchargement abandonné")

    long = wide.stack("Ticker", future_stack=True).reset_index()
    long = long.rename(columns={"Date": "date", "Ticker": "ticker", **_YF_RENAME})[COLUMNS]
    long["date"] = pd.to_datetime(long["date"])
    missing = sorted(set(p.tickers) - set(long["ticker"].unique()))
    if missing:
        raise RuntimeError(f"Tickers absents de la réponse : {missing}")
    for col in PRICE_COLUMNS:
        long[col] = long[col].astype("float64")
    validate_schema(long)

    p.raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    out = p.raw_dir / f"{p.source}_{stamp}.parquet"
    if out.exists():
        raise FileExistsError(f"{out} existe déjà : on n'écrase pas des données brutes")
    long.to_parquet(out, index=False)

    import yfinance
    meta = {
        "source": p.source, "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "tickers": p.tickers, "start": p.start, "end_exclusive_requested": p.end,
        "yfinance_version": yfinance.__version__, "auto_adjust": False,
        "n_rows": len(long),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load_prices(path: str | Path) -> pd.DataFrame:
    """Charge un Parquet de prix, vérifie le schéma, trie par (ticker, date)."""
    df = pd.read_parquet(path)
    validate_schema(df)
    return df.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def _main() -> None:
    """`uv run python -m ialab.data.prices` : télécharge (run réel), puis extrait la fixture."""
    from ialab.config import load_config

    cfg = load_config()
    raw = download_prices(cfg)
    print(f"Brut   : {raw}")
    print(f"Fixture: {make_fixture(raw, cfg)}")


def make_fixture(raw_path: str | Path, cfg: Config) -> Path:
    """Extrait un petit échantillon RÉEL (quelques tickers, quelques mois) du téléchargement brut."""
    fx = cfg.fixture
    df = load_prices(raw_path)
    keep = df["ticker"].isin(fx.tickers) & df["date"].between(fx.start, fx.end)
    sample = df[keep].reset_index(drop=True)
    if sample.empty:
        raise RuntimeError("L'extrait de fixture est vide : vérifier tickers et dates dans la config")
    fx.path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(fx.path, index=False)
    return fx.path


if __name__ == "__main__":
    _main()
