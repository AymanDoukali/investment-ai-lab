"""Chargement de la configuration TOML (D5).

Pourquoi un chargement typé : une clé manquante ou mal typée doit échouer tout de suite
et bruyamment, jamais être remplacée par une valeur par défaut qui masque l'erreur.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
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
class FeaturesConfig:
    horizons: list[int]
    entry_lag: int
    momentum_window: int
    momentum_skip: int
    reversal_window: int
    vol_window: int
    panel_path: Path


@dataclass(frozen=True)
class ValidationConfig:
    lock_start: str
    first_test_year: int
    min_stocks_per_day: int
    nw_lag: int


@dataclass(frozen=True)
class ModelConfig:
    objective: str
    num_leaves: int
    learning_rate: float
    n_estimators: int
    min_child_samples: int
    feature_fraction: float
    bagging_fraction: float
    bagging_freq: int
    n_seeds: int
    seed_base: int
    max_trees_early: int
    early_stopping_rounds: int
    inner_valid_sessions: int
    features_dir: Path
    oof_dir: Path


@dataclass(frozen=True)
class ZooConfig:
    neutral_rank: float
    n_seeds: int
    ridge_alpha: float
    et_n_estimators: int
    et_min_samples_leaf: int
    et_max_features: float
    cb_iterations: int
    cb_depth: int
    cb_learning_rate: float
    rank_levels: int
    rank_truncation: int
    rank_n_estimators: int
    mlp_hidden: list[int]
    mlp_learning_rate: float
    mlp_batch_size: int
    mlp_epochs: int


@dataclass(frozen=True)
class TrackingConfig:
    experiment: str
    dir: Path


@dataclass(frozen=True)
class BacktestConfig:
    top_fraction: float
    cost_bps: float
    cost_sensitivity_bps: list[float]
    days_per_year: int
    smooth_days: list[int]
    buffer_fractions: list[float]
    significance_t: float
    hold_days: list[int]
    hold_buffer: float
    agreement_lambdas: list[float]
    agreement_holds: list[int]
    extremity_buckets: int


@dataclass(frozen=True)
class VixConfig:
    url: str
    raw_dir: Path
    pct_window: int
    change_days: int
    regimes: int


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
    features_prices_path: Path
    features_tickers: list[str]
    features_start: str
    features_end: str
    panel_start: str
    panel_end: str
    validation_lock_start: str
    validation_first_test_year: int
    validation_min_stocks_per_day: int
    model_n_estimators: int
    model_min_child_samples: int
    model_n_seeds: int
    model_max_trees_early: int
    model_early_stopping_rounds: int
    model_inner_valid_sessions: int
    zoo_n_seeds: int
    zoo_et_n_estimators: int
    zoo_et_min_samples_leaf: int
    zoo_cb_iterations: int
    zoo_rank_n_estimators: int
    zoo_mlp_epochs: int


@dataclass(frozen=True)
class Config:
    prices: PricesConfig
    universe: UniverseConfig
    checks: ChecksConfig
    features: FeaturesConfig
    validation: ValidationConfig
    model: ModelConfig
    zoo: ZooConfig
    tracking: TrackingConfig
    backtest: BacktestConfig
    vix: VixConfig
    fixture: FixtureConfig


def with_horizon(cfg: Config, h: int) -> Config:
    """Même configuration, un seul horizon de cible `h` (D25). La purge du découpage devient entry_lag + `h` (D15), sans toucher à la
    configuration par défaut : les expériences à 5 jours gardent leur découpage."""
    return replace(cfg, features=replace(cfg.features, horizons=[h]))


def load_config(path: str | Path = ROOT / "config" / "default.toml") -> Config:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    # Les accès par clé directe lèvent KeyError si une clé manque : voulu.
    p, c, fx, u, ft, va = raw["prices"], raw["checks"], raw["fixture"], raw["universe"], raw["features"], raw["validation"]
    m, z, tr, bt, vx = raw["model"], raw["zoo"], raw["tracking"], raw["backtest"], raw["vix"]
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
        features=FeaturesConfig(
            horizons=[int(h) for h in ft["horizons"]],
            entry_lag=int(ft["entry_lag"]),
            momentum_window=int(ft["momentum_window"]),
            momentum_skip=int(ft["momentum_skip"]),
            reversal_window=int(ft["reversal_window"]),
            vol_window=int(ft["vol_window"]),
            panel_path=ROOT / ft["panel_path"],
        ),
        validation=ValidationConfig(
            lock_start=str(va["lock_start"]),
            first_test_year=int(va["first_test_year"]),
            min_stocks_per_day=int(va["min_stocks_per_day"]),
            nw_lag=int(va["nw_lag"]),
        ),
        model=ModelConfig(
            objective=str(m["objective"]),
            num_leaves=int(m["num_leaves"]),
            learning_rate=float(m["learning_rate"]),
            n_estimators=int(m["n_estimators"]),
            min_child_samples=int(m["min_child_samples"]),
            feature_fraction=float(m["feature_fraction"]),
            bagging_fraction=float(m["bagging_fraction"]),
            bagging_freq=int(m["bagging_freq"]),
            n_seeds=int(m["n_seeds"]),
            seed_base=int(m["seed_base"]),
            max_trees_early=int(m["max_trees_early"]),
            early_stopping_rounds=int(m["early_stopping_rounds"]),
            inner_valid_sessions=int(m["inner_valid_sessions"]),
            features_dir=ROOT / m["features_dir"],
            oof_dir=ROOT / m["oof_dir"],
        ),
        zoo=ZooConfig(
            neutral_rank=float(z["neutral_rank"]),
            n_seeds=int(z["n_seeds"]),
            ridge_alpha=float(z["ridge_alpha"]),
            et_n_estimators=int(z["et_n_estimators"]),
            et_min_samples_leaf=int(z["et_min_samples_leaf"]),
            et_max_features=float(z["et_max_features"]),
            cb_iterations=int(z["cb_iterations"]),
            cb_depth=int(z["cb_depth"]),
            cb_learning_rate=float(z["cb_learning_rate"]),
            rank_levels=int(z["rank_levels"]),
            rank_truncation=int(z["rank_truncation"]),
            rank_n_estimators=int(z["rank_n_estimators"]),
            mlp_hidden=[int(h) for h in z["mlp_hidden"]],
            mlp_learning_rate=float(z["mlp_learning_rate"]),
            mlp_batch_size=int(z["mlp_batch_size"]),
            mlp_epochs=int(z["mlp_epochs"]),
        ),
        tracking=TrackingConfig(experiment=str(tr["experiment"]), dir=ROOT / tr["dir"]),
        backtest=BacktestConfig(top_fraction=float(bt["top_fraction"]), cost_bps=float(bt["cost_bps"]),
                                cost_sensitivity_bps=[float(b) for b in bt["cost_sensitivity_bps"]], days_per_year=int(bt["days_per_year"]),
                                smooth_days=[int(m) for m in bt["smooth_days"]], buffer_fractions=[float(q) for q in bt["buffer_fractions"]],
                                significance_t=float(bt["significance_t"]), hold_days=[int(h) for h in bt["hold_days"]],
                                hold_buffer=float(bt["hold_buffer"]),
                                agreement_lambdas=[float(x) for x in bt["agreement_lambdas"]], agreement_holds=[int(h) for h in bt["agreement_holds"]],
                                extremity_buckets=int(bt["extremity_buckets"])),
        vix=VixConfig(url=str(vx["url"]), raw_dir=ROOT / vx["raw_dir"], pct_window=int(vx["pct_window"]),
                      change_days=int(vx["change_days"]), regimes=int(vx["regimes"])),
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
            features_prices_path=ROOT / fx["features_prices_path"],
            features_tickers=[str(t) for t in fx["features_tickers"]],
            features_start=str(fx["features_start"]),
            features_end=str(fx["features_end"]),
            panel_start=str(fx["panel_start"]),
            panel_end=str(fx["panel_end"]),
            validation_lock_start=str(fx["validation_lock_start"]),
            validation_first_test_year=int(fx["validation_first_test_year"]),
            validation_min_stocks_per_day=int(fx["validation_min_stocks_per_day"]),
            model_n_estimators=int(fx["model_n_estimators"]),
            model_min_child_samples=int(fx["model_min_child_samples"]),
            model_n_seeds=int(fx["model_n_seeds"]),
            model_max_trees_early=int(fx["model_max_trees_early"]),
            model_early_stopping_rounds=int(fx["model_early_stopping_rounds"]),
            model_inner_valid_sessions=int(fx["model_inner_valid_sessions"]),
            zoo_n_seeds=int(fx["zoo_n_seeds"]),
            zoo_et_n_estimators=int(fx["zoo_et_n_estimators"]),
            zoo_et_min_samples_leaf=int(fx["zoo_et_min_samples_leaf"]),
            zoo_cb_iterations=int(fx["zoo_cb_iterations"]),
            zoo_rank_n_estimators=int(fx["zoo_rank_n_estimators"]),
            zoo_mlp_epochs=int(fx["zoo_mlp_epochs"]),
        ),
    )
