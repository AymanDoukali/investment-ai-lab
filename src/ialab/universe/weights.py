"""Borne du manque en capitalisation : quel poids d'indice représentent les titres sans prix ?

Le manque en nombre de titres surestime le problème (les radiés sont plutôt petits). Le jeu de poids
par année (source non vérifiée, champ Ticker non fiable) n'est utilisé QUE par nom de société, et le
résultat est une borne basse : les noms non appariés restent hors du calcul.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path

import pandas as pd

_STOP = {"inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "the", "holdings", "holding",
         "group", "class", "a", "b", "c", "cl", "incorporated", "llc", "lp", "sa", "nv", "de"}
FUZZY_CUTOFF = 0.88  # choisi sur 6 années de données réelles ; en dessous, trop de faux appariements


def norm_name(x: str) -> str:
    t = re.sub(r"[^a-z0-9 ]", " ", str(x).lower().replace("&", " and "))
    return " ".join(w for w in t.split() if w not in _STOP)


def load_weights(weights_dir: Path) -> dict[int, pd.DataFrame]:
    out = {int(f.stem): pd.read_csv(f) for f in sorted(Path(weights_dir).glob("*.csv"))}
    if not out:
        raise FileNotFoundError(f"Aucun fichier de poids dans {weights_dir}")
    for y, d in out.items():
        if not {"Company", "Weight"} <= set(d.columns) or abs(d["Weight"].sum() - 100) > 1:
            raise ValueError(f"{y}.csv : colonnes Company/Weight attendues, poids sommant à ~100")
    return out


def ticker_names(history: pd.DataFrame, events: pd.DataFrame) -> dict[str, str]:
    """Nom de société par ticker, d'après l'historique de C puis ses événements."""
    names = history.drop_duplicates("symbol").set_index("symbol")["name"].to_dict()
    for r in events.itertuples():
        names.setdefault(r.old_symbol, r.old_name)
        names.setdefault(r.new_symbol, r.new_name)
    return names


def _match(tickers: list[str], names: dict[str, str], k_norm: list[str], used: set[int]) -> list[int | None]:
    res = []
    for t in tickers:
        n = norm_name(names[t]) if t in names else ""
        hit = next((i for i, x in enumerate(k_norm) if x == n and i not in used), None) if n else None
        if hit is None and n:
            free = [x for i, x in enumerate(k_norm) if i not in used]
            best = difflib.get_close_matches(n, free, n=1, cutoff=FUZZY_CUTOFF)
            hit = next((i for i, x in enumerate(k_norm) if x == best[0] and i not in used), None) if best else None
        if hit is not None:
            used.add(hit)
        res.append(hit)
    return res


def missing_weight_by_year(md: pd.DataFrame, names: dict[str, str], weights: dict[int, pd.DataFrame],
                           years: list[int]) -> pd.DataFrame:
    """Au premier jour de séance de chaque année : poids d'indice des titres sans prix (borne basse)
    et estimation si le poids non apparié se répartit comme le poids apparié (HYPOTHÈSE)."""
    rows = []
    for y in years:
        day = md[md["date"] == md.loc[md["date"].dt.year == y, "date"].min()]
        k = weights[y]
        k_norm = [norm_name(c) for c in k["Company"]]
        used: set[int] = set()
        miss = _match(day.loc[~day["has_price"], "ticker"].tolist(), names, k_norm, used)
        ok = _match(day.loc[day["has_price"], "ticker"].tolist(), names, k_norm, used)
        wm = sum(k["Weight"].iloc[i] for i in miss if i is not None)
        wo = sum(k["Weight"].iloc[i] for i in ok if i is not None)
        rows.append({"année": y, "part en nombre (%)": 100 * (~day["has_price"]).mean(),
                     "poids sans prix, borne basse (%)": wm,
                     "estimation si non-apparié proportionnel (%)": 100 * wm / (wm + wo) if wm + wo else float("nan"),
                     "poids du jeu non apparié (%)": 100 - wm - wo})
    return pd.DataFrame(rows).set_index("année")
