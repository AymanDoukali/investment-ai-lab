"""Suivi MLflow (D19) : chaque modèle entraîné est conservé, avec ses paramètres, sa période et ses mesures.

Magasin SQLite local (`mlruns/`, git-ignoré) : MLflow 3.18 refuse le magasin « fichiers ». Une série (ex. `zoo_catboost`)
= un run parent (configuration, version du code, empreintes des données, prédictions) ; chaque modèle (pli x graine)
= un run enfant avec son modèle rechargeable. Le code d'entraînement ne dépend pas de MLflow : il appelle un crochet.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # message promotionnel de MLflow, sans intérêt ici
# Sans cela, MLflow copie uv.lock et pyproject.toml dans CHAQUE modèle et lance `uv export` à chaque fois : lent et lourd.
# Les versions sont déjà fixées explicitement (pip_requirements) et le commit Git est consigné dans le run parent.
os.environ.setdefault("MLFLOW_LOG_UV_FILES", "false")
os.environ.setdefault("MLFLOW_UV_AUTO_DETECT", "false")

import mlflow  # noqa: E402

from ialab.config import ROOT, Config  # noqa: E402

# Types scikit-learn que skops doit accepter pour NOS propres fichiers (arbres d'ExtraTrees, optimiseur du MLP).
TRUSTED_SKLEARN = ["sklearn.tree._tree.Tree", "sklearn.neural_network._stochastic_optimizers.AdamOptimizer"]
SUMMARY_METRICS = {"RankIC par graine (moyenne)": "rankic_par_graine", "écart-type entre graines": "ecart_type_graines",
                   "RankIC du score moyenné": "rankic_score_moyenne", "IC (Pearson) du score moyenné": "ic_pearson_score_moyenne",
                   "ICIR": "icir", "t Newey-West": "t_newey_west", "plis > 0": "plis_positifs",
                   "plis > meilleure référence": "plis_meilleurs_que_reference"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip()
    try:
        return {"git.commit": run("rev-parse", "HEAD"), "git.fichiers_modifies": str(len(run("status", "--porcelain").splitlines()))}
    except (OSError, subprocess.CalledProcessError):
        return {"git.commit": "inconnu", "git.fichiers_modifies": "inconnu"}  # signalé, jamais masqué


def _flat(prefix: str, obj) -> dict:
    return {f"{prefix}.{f.name}": str(getattr(obj, f.name)) for f in fields(obj)} if is_dataclass(obj) else {}


def _log_model(model) -> None:
    import catboost
    import lightgbm

    def reqs(*pkgs):
        return [f"{p}=={md.version(p)}" for p in pkgs]  # explicites : MLflow n'a pas à deviner (et pip n'est pas dans l'environnement uv)
    if isinstance(model, lightgbm.Booster):
        mlflow.lightgbm.log_model(model, name="model", pip_requirements=reqs("lightgbm"))
    elif isinstance(model, catboost.CatBoost):
        mlflow.catboost.log_model(model, name="model", pip_requirements=reqs("catboost"))
    else:
        mlflow.sklearn.log_model(model, name="model", pip_requirements=reqs("scikit-learn"), skops_trusted_types=TRUSTED_SKLEARN)


class _Run:
    def __init__(self, label: str, exp_id: str):
        self.label, self.exp_id = label, exp_id

    def on_model(self, fold, seed: int, model, row: dict) -> None:
        """Conserve un modèle (un pli, une graine) : paramètres, période, mesures d'entraînement, modèle rechargeable."""
        with mlflow.start_run(run_name=f"{self.label}/{fold.name}/s{seed}", experiment_id=self.exp_id, nested=True,
                              tags={"ialab.label": self.label, "ialab.role": "model", "ialab.fold": fold.name, "ialab.seed": str(seed)}):
            mlflow.log_params({"fold": fold.name, "seed": seed, "train_end": str(fold.train_end.date()),
                               "test_start": str(fold.test_start.date()), "test_end": str(fold.test_end.date())})
            m = {"lignes_entrainement": row["lignes entraînement"], "lignes_test": row["lignes test"], "secondes": row["secondes"]}
            if row["arbres"] == row["arbres"]:  # pas NaN : ridge et MLP n'ont pas d'arbres
                m["arbres"] = row["arbres"]
            mlflow.log_metrics({k: float(v) for k, v in m.items()})
            _log_model(model)

    def log_results(self, preds, info, imp) -> None:
        """Prédictions de test, informations par modèle et importances, en fichiers du run parent."""
        with tempfile.TemporaryDirectory() as d:
            for name, df in (("preds", preds), ("info", info), ("imp", imp)):
                df.to_parquet(Path(d) / f"{name}.parquet", index=False)
            mlflow.log_artifacts(d, "resultats")


class Tracking:
    """`Tracking(cfg, params, hash_files)` : `params` = informations libres à consigner (jeu de variables, famille...) ;
    `hash_files` = fichiers de données dont l'empreinte SHA-256 est consignée (reproductibilité)."""

    def __init__(self, cfg: Config, params: dict | None = None, hash_files: dict[str, Path] | None = None, root: Path | None = None):
        d = (root / cfg.tracking.dir.name) if root else cfg.tracking.dir
        d.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{(d / 'mlflow.db').as_posix()}")
        exp = mlflow.get_experiment_by_name(cfg.tracking.experiment)
        self.exp_id = exp.experiment_id if exp else mlflow.create_experiment(cfg.tracking.experiment, artifact_location=(d / "artifacts").resolve().as_uri())
        self.cfg, self.params, self.hash_files, self.store = cfg, dict(params or {}), hash_files or {}, d

    @contextmanager
    def start(self, label: str):
        params = {**_git(), **{f"donnees.{k}": sha256(p) for k, p in self.hash_files.items()}, **self.params,
                  **_flat("model", self.cfg.model), **_flat("zoo", self.cfg.zoo), **_flat("features", self.cfg.features),
                  **_flat("validation", self.cfg.validation)}
        with mlflow.start_run(experiment_id=self.exp_id, run_name=label, tags={"ialab.label": label, "ialab.role": "parent"}) as parent:
            mlflow.log_params(params)
            mlflow.log_artifact(str(ROOT / "config" / "default.toml"), "config")
            yield _Run(label, self.exp_id)

    def log_summary(self, summary, mapping: dict[str, str] | None = None) -> list[str]:
        """Consigne les mesures de `run_summary` sur le dernier run parent de chaque série.

        `mapping` : nom de la série dans le tableau -> libellé du run (ex. "ridge" -> "zoo_ridge"). Renvoie les séries sans run
        (ex. l'ensemble, qui n'est pas un modèle entraîné) : elles sont signalées, pas ignorées en silence.
        """
        client, missing = mlflow.MlflowClient(), []
        for serie, row in summary.iterrows():
            label = (mapping or {}).get(serie, serie)
            runs = client.search_runs([self.exp_id], f"tags.`ialab.label` = '{label}' and tags.`ialab.role` = 'parent'",
                                      order_by=["attributes.start_time DESC"], max_results=1)
            if not runs:
                missing.append(serie)
                continue
            for k, name in SUMMARY_METRICS.items():
                if k in row and row[k] == row[k]:
                    client.log_metric(runs[0].info.run_id, name, float(row[k]))
        return missing
