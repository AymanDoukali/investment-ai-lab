"""Téléchargement des fichiers bruts d'appartenance à l'indice (GitHub), épinglés par commit.

Pourquoi épingler : les dépôts sont mis à jour à la main. Sans le SHA du commit, on ne pourrait
plus retrouver la version exacte qui a produit nos résultats.
"""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from ialab.config import Config

# User-Agent générique : on n'envoie aucune information personnelle à l'extérieur.
_HEADERS = {"User-Agent": "ialab-research-client"}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:  # lève HTTPError si != 2xx : voulu
        return resp.read()


def _commit_sha(repo: str, branch: str) -> str:
    data = json.loads(_get(f"https://api.github.com/repos/{repo}/commits/{branch}"))
    return data["sha"]


def download_universe_files(cfg: Config) -> list[Path]:
    """RUN RÉEL (réseau, GitHub). Un fichier brut + un .json de métadonnées par entrée de la config.

    N'écrase jamais un fichier existant.
    """
    u = cfg.universe
    u.raw_dir.mkdir(parents=True, exist_ok=True)
    shas: dict[tuple[str, str], str] = {}
    written: list[Path] = []
    for f in u.files:
        sha = shas.setdefault((f.repo, f.branch), _commit_sha(f.repo, f.branch))
        url = f"https://raw.githubusercontent.com/{f.repo}/{sha}/{urllib.parse.quote(f.path)}"
        out = u.raw_dir / f"{f.name}_{sha[:7]}.csv"
        if out.exists():
            raise FileExistsError(f"{out} existe déjà : on n'écrase pas des données brutes")
        content = _get(url)
        if not content:
            raise RuntimeError(f"Fichier vide reçu pour {url}")
        out.write_bytes(content)
        out.with_suffix(".json").write_text(json.dumps({
            "name": f.name, "repo": f.repo, "branch": f.branch, "commit_sha": sha, "path": f.path,
            "url": url, "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
        }, indent=2), encoding="utf-8")
        written.append(out)
    return written


if __name__ == "__main__":
    from ialab.config import load_config

    for p in download_universe_files(load_config()):
        print(p)
