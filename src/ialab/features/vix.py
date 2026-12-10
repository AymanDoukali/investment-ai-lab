"""B2 (D28) : le VIX comme information de contexte de marché.

Le VIX est la même valeur pour tous les titres d'un jour. Notre cible est un rang du jour : il ne peut donc pas prédire le niveau,
seulement servir (1) en interaction dans un modèle à arbres (« quand le VIX est haut, tel signal compte plus ») et (2) à découper
l'évaluation par régime. Source : série FRED VIXCLS (CBOE), clôture quotidienne.

Point-in-time : la valeur du jour t est la clôture de t ; FRED la publie le matin de t+1 ; nos entrées se font à la clôture t+1 (D13),
donc elle est connue à temps. Les deux variables n'utilisent que le passé : un jour sans VIX reste VIDE, jamais reporté.
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ialab.config import Config

SERIES = "VIXCLS"


def parse_vix(content: bytes) -> pd.Series:
    """CSV FRED (deux colonnes : date, VIXCLS) -> série du VIX indexée par date ; un jour sans valeur (« . » ou vide) devient NaN.

    Refuse tout format inattendu plutôt que de le deviner (une page d'erreur HTML ne doit jamais passer pour des données).
    Le format exact n'avait pas été vu avant le premier téléchargement : ce contrôle le vérifie au moment voulu.
    """
    try:
        df = pd.read_csv(io.BytesIO(content), dtype=str)
    except Exception as e:  # contenu non CSV
        raise ValueError(f"Contenu illisible comme CSV : {content[:200]!r}") from e
    if df.shape[1] != 2 or df.columns[1] != SERIES:
        raise ValueError(f"Format inattendu : colonnes {list(df.columns)} (attendu : deux colonnes, la seconde nommée {SERIES})")
    dates = pd.to_datetime(df.iloc[:, 0], format="%Y-%m-%d", errors="raise")
    raw = df.iloc[:, 1].str.strip()
    vals = pd.to_numeric(raw.where(~raw.isin([".", ""])), errors="raise")
    s = pd.Series(vals.to_numpy(float), index=pd.DatetimeIndex(dates, name="date"), name="vix")
    if not s.index.is_monotonic_increasing or s.index.has_duplicates:
        raise ValueError("Dates du VIX non croissantes ou dupliquées")
    if (s.dropna() <= 0).any():
        raise ValueError("VIX nul ou négatif : donnée corrompue")
    return s


def _fetch(url: str) -> bytes:
    """GET sans en-tête personnalisé (identifiant par défaut de urllib). FRED coupe la connexion quand le client s'annonce avec un nom
    inconnu (« ialab-research-client », celui des dépôts GitHub : RemoteDisconnected, constaté le 2026-12-10) mais répond à l'identifiant
    par défaut de Python ; ce dernier ne contient aucune information personnelle."""
    with urllib.request.urlopen(url, timeout=60) as resp:  # lève HTTPError si != 2xx : voulu
        return resp.read()


def download_vix(cfg: Config, fetch: Callable[[str], bytes] = _fetch) -> Path:
    """RUN RÉEL (réseau, FRED). Un CSV brut daté + un .json de métadonnées ; n'écrase jamais un fichier existant (D3).

    Le contenu est validé AVANT d'être écrit : une réponse inattendue lève une erreur et n'écrit rien.
    """
    v = cfg.vix
    v.raw_dir.mkdir(parents=True, exist_ok=True)
    out = v.raw_dir / f"fred_{SERIES}_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv"
    if out.exists():
        raise FileExistsError(f"{out} existe déjà : on n'écrase pas des données brutes")
    content = fetch(v.url)
    s = parse_vix(content)
    out.write_bytes(content)
    out.with_suffix(".json").write_text(json.dumps({
        "series": SERIES, "url": v.url, "downloaded_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(), "rows": len(s), "missing": int(s.isna().sum()),
        "first_date": str(s.index[0].date()), "last_date": str(s.index[-1].date()),
    }, indent=2), encoding="utf-8")
    return out


def latest_vix_file(cfg: Config) -> Path:
    files = sorted(cfg.vix.raw_dir.glob(f"fred_{SERIES}_*.csv"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier VIX dans {cfg.vix.raw_dir} : lancer `python -m ialab.features.vix download` (après accord)")
    return files[-1]


def vix_features(vix: pd.Series, pct_window: int, change_days: int) -> pd.DataFrame:
    """Deux variables, indexées par les dates du VIX. Chacune n'utilise que les observations jusqu'à t.

    - `vix_pct<W>` : part des W dernières observations (t comprise) inférieures ou égales à celle de t, dans ]0, 1].
      Un percentile glissant plutôt que le niveau brut : le niveau absolu du VIX n'a pas le même sens d'une époque à l'autre.
    - `dvix<k>` : log(VIX_t / VIX_{t-k}), k observations plus tôt.
    """
    v = vix.dropna()
    a = v.to_numpy(float)
    pct = np.full(len(a), np.nan)
    if len(a) >= pct_window:
        w = sliding_window_view(a, pct_window)
        pct[pct_window - 1:] = (w <= w[:, -1:]).mean(axis=1)
    d = np.log(v / v.shift(change_days)).to_numpy()
    return pd.DataFrame({f"vix_pct{pct_window}": pct, f"dvix{change_days}": d}, index=v.index)


def add_vix(feats: pd.DataFrame, vixf: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les variables VIX à un jeu de variables (colonnes date, ticker, ...), même ordre de lignes. Jour sans VIX : vide."""
    out = feats.copy()
    for c in vixf.columns:
        out[c] = vixf[c].reindex(pd.DatetimeIndex(out["date"])).to_numpy(np.float32)
    return out


def regime_labels(vix: pd.Series, dev_dates: pd.DatetimeIndex, n: int) -> pd.Series:
    """Régime de chaque jour de développement : 0 = VIX le plus bas ... n-1 = le plus haut (quantiles du VIX sur ces jours).

    DESCRIPTIF : les seuils utilisent toute la période de développement, donc ce n'est pas une règle de trading (qui exigerait une
    définition causale). Les jours hors `dev_dates` (donc la période sous clé) ne reçoivent pas de régime.
    """
    v = vix.reindex(dev_dates).dropna()
    thr = v.quantile([k / n for k in range(1, n)]).to_numpy()
    return pd.Series(np.searchsorted(thr, v.to_numpy(), side="right"), index=v.index, name="regime")


def synthetic_vix(dates: pd.DatetimeIndex, seed: int = 0) -> pd.Series:
    """VIX SYNTHÉTIQUE (marche aléatoire autour de 18) : tests de fumée du mode fixture uniquement, jamais un résultat."""
    rng = np.random.default_rng(seed)
    x = np.zeros(len(dates))
    for i in range(1, len(dates)):
        x[i] = 0.97 * x[i - 1] + rng.normal(0, 0.06)
    return pd.Series(18 * np.exp(x), index=pd.DatetimeIndex(dates, name="date"), name="vix")


def _main() -> None:
    """`uv run python -m ialab.features.vix download` (RÉSEAU, après accord) puis `... build` (local : prix12 + 2 variables VIX)."""
    import sys

    from ialab.config import load_config
    from ialab.features.sets import features_path

    cfg = load_config()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        print(download_vix(cfg))
    elif cmd == "build":
        src = latest_vix_file(cfg)
        vix = parse_vix(src.read_bytes())
        vixf = vix_features(vix, cfg.vix.pct_window, cfg.vix.change_days)
        feats = add_vix(pd.read_parquet(features_path(cfg, "prix12")), vixf)
        feats.to_parquet(features_path(cfg, "prix12vix"), index=False)
        new = list(vixf.columns)
        print(src.name, feats.shape, "vides (%) :", (100 * feats[new].isna().mean()).round(2).to_dict(), features_path(cfg, "prix12vix"))
    else:
        raise SystemExit("usage : python -m ialab.features.vix [download|build]")


if __name__ == "__main__":
    _main()
