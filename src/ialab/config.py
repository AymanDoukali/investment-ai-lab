"""Chargement de la configuration TOML (D5).

Pourquoi un chargement typé : une clé manquante ou mal typée doit échouer tout de suite
et bruyamment, jamais être remplacée par une valeur par défaut qui masque l'erreur.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PricesConfig:
    source: str
    tickers: list[str]
    start: str
    end: str
    raw_dir: Path


@dataclass(frozen=True)
class UniverseFile:
    name: str
    repo: str
    branch: str
    path: str


@dataclass(frozen=True)
class UniverseConfig:
    index: str
    start: str
    end: str
    raw_dir: Path
    aliases_path: Path
    weights_dir: Path
    prices_start: str
    prices_dir: Path
    reference_ticker: str
    pause_seconds: float
    files: list[UniverseFile]


@dataclass(frozen=True)
class ChecksConfig:
    max_daily_move: float


@dataclass(frozen=True)
class FixtureConfig:
    path: Path
    tickers: list[str]
    start: str
    end: str
    universe_a_path: Path
    universe_c_path: Path
    universe_start: str
    universe_end: str
    coverage_prices_path: Path
    coverage_status_path: Path
    coverage_start: str
    coverage_end: str


@dataclass(frozen=True)
class Config:
    prices: PricesConfig
    universe: UniverseConfig
    checks: ChecksConfig
    fixture: FixtureConfig


def load_config(path: str | Path = ROOT / "config" / "default.toml") -> Config:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    # Les accès par clé directe lèvent KeyError si une clé manque : voulu.
    p, c, fx, u = raw["prices"], raw["checks"], raw["fixture"], raw["universe"]
    return Config(
        universe=UniverseConfig(
            index=str(u["index"]),
            start=str(u["start"]),
            end=str(u["end"]),
            raw_dir=ROOT / u["raw_dir"],
            aliases_path=ROOT / u["aliases_path"],
            weights_dir=ROOT / u["weights_dir"],
            prices_start=str(u["prices_start"]),
            prices_dir=ROOT / u["prices_dir"],
            reference_ticker=str(u["reference_ticker"]),
            pause_seconds=float(u["pause_seconds"]),
            files=[UniverseFile(str(f["name"]), str(f["repo"]), str(f["branch"]), str(f["path"]))
                   for f in u["files"]],
        ),
        prices=PricesConfig(
            source=str(p["source"]),
            tickers=[str(t) for t in p["tickers"]],
            start=str(p["start"]),
            end=str(p["end"]),
            raw_dir=ROOT / p["raw_dir"],
        ),
        checks=ChecksConfig(max_daily_move=float(c["max_daily_move"])),
        fixture=FixtureConfig(
            path=ROOT / fx["path"],
            tickers=[str(t) for t in fx["tickers"]],
            start=str(fx["start"]),
            end=str(fx["end"]),
            universe_a_path=ROOT / fx["universe_a_path"],
            universe_c_path=ROOT / fx["universe_c_path"],
            universe_start=str(fx["universe_start"]),
            universe_end=str(fx["universe_end"]),
            coverage_prices_path=ROOT / fx["coverage_prices_path"],
            coverage_status_path=ROOT / fx["coverage_status_path"],
            coverage_start=str(fx["coverage_start"]),
            coverage_end=str(fx["coverage_end"]),
        ),
    )
