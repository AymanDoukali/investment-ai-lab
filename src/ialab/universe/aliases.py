"""Table d'alias : relie un ticker d'A au symbole sous lequel Yahoo garde les prix de la MÊME société.

Pourquoi : un ticker n'est pas un identifiant. Quand une société change de nom, Yahoo ne garde que
le nouveau symbole ; l'ancien disparaît, ou pire, désigne plus tard une autre société.

Règle de sûreté : un alias faux injecte les prix d'une autre société, ce qui est pire qu'un prix
manquant. Un alias n'est donc appliqué (statut `verified`) que si tous les contrôles passent.
Les cas moins sûrs restent `proposed` (en attente de validation d'Ayman) ; les refus sont conservés
avec leur raison (`rejected`), pour ne jamais redécouvrir le même piège.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ialab.universe.membership import membership_intervals

COLUMNS = ["ticker", "price_symbol", "valid_from", "valid_to", "source", "status", "evidence"]
STATUSES = {"verified", "proposed", "rejected"}


def load_aliases(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["valid_from", "valid_to"])
    if list(df.columns) != COLUMNS:
        raise ValueError(f"Colonnes attendues {COLUMNS}, reçues {list(df.columns)}")
    bad = set(df["status"]) - STATUSES
    if bad:
        raise ValueError(f"Statuts inconnus : {bad}")
    if df.loc[df["status"] == "verified", "ticker"].duplicated().any():
        raise ValueError("Un ticker a plusieurs alias `verified`")
    return df


def apply_aliases(md: pd.DataFrame, aliases: pd.DataFrame) -> pd.DataFrame:
    """Remplace, dans les jours-membres, le ticker d'A par le symbole de prix (alias `verified` seulement).

    Lève une erreur si un couple (date, symbole) apparaît deux fois après remplacement : cela veut
    dire que l'ancien et le nouveau ticker sont membres le même jour, donc que ce n'est pas un alias.
    Exception : source `a_duplicate` = erreur connue d'A qui compte une même société sous deux tickers.
    Les jours où les deux sont membres, l'ancien est supprimé (un seul jour-membre) ; ailleurs il est remplacé.
    """
    out = md.copy()
    for a in aliases[aliases["status"] == "verified"].itertuples():
        m = (out["ticker"] == a.ticker) & out["date"].between(a.valid_from, a.valid_to)
        if a.source == "a_duplicate":
            both = set(out.loc[out["ticker"] == a.price_symbol, "date"])
            out = out[~(m & out["date"].isin(both))]
            m = (out["ticker"] == a.ticker) & out["date"].between(a.valid_from, a.valid_to)
        out.loc[m, "ticker"] = a.price_symbol
    dup = out.duplicated(["date", "ticker"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} jours-membres en double après alias, p. ex. "
                         f"{out.loc[dup, ['date', 'ticker']].iloc[0].tolist()}")
    return out


def _ticker_facts(md: pd.DataFrame) -> pd.DataFrame:
    return md.groupby("ticker").agg(first=("date", "min"), last=("date", "max"),
                                    days=("date", "size"), priced=("has_price", "sum"))


def propose_event_aliases(events: pd.DataFrame, md: pd.DataFrame, prices: pd.DataFrame,
                          tol_days: int = 10) -> pd.DataFrame:
    """Cas 1 : renommages documentés par C (`ticker_change`), acceptés seulement si tout concorde.

    `md` = jours-membres AVANT alias (colonnes date, ticker, has_price). Contrôles :
      1. le nouveau symbole a des prix chez Yahoo, depuis l'entrée du titre ;
      2. l'ancien et le nouveau ticker ne sont jamais membres le même jour ;
      3. la sortie de l'ancien ticker est cohérente avec A : soit la date de l'événement de C est proche
         de cette sortie, soit A fait entrer le nouveau ticker dans la semaine qui suit (C date parfois
         mal un renommage ; le passage de relais dans A est alors la preuve). Sans objet si l'ancien
         ticker est encore membre à la fin des données.
    Les prix Yahoo de l'ancien symbole sont ignorés sur toute la fenêtre (ils peuvent être d'une autre société).
    """
    facts, tol = _ticker_facts(md), pd.Timedelta(days=tol_days)
    first_px = prices.groupby("ticker")["date"].min()
    days_of = md.groupby("ticker")["date"].apply(set)
    rows = []
    for e in events[events["event_type"] == "ticker_change"].drop_duplicates("old_symbol").itertuples():
        old, new = e.old_symbol, e.new_symbol
        if old not in facts.index:
            continue
        f, why = facts.loc[old], []
        if new not in first_px.index:
            why.append("nouveau symbole sans prix chez Yahoo")
        elif first_px[new] > f["first"] + tol:
            why.append(f"prix du nouveau symbole depuis {first_px[new].date()}, après l'entrée {f['first'].date()}")
        ov = len(days_of[old] & days_of.get(new, set()))
        if ov:
            why.append(f"{ov} jours où l'ancien et le nouveau ticker sont tous deux membres")
        if f["last"] < md["date"].max():  # ancien ticker sorti de l'indice avant la fin des données
            handoff = new in facts.index and 0 < (facts.loc[new, "first"] - f["last"]).days <= 7
            if abs(e.event_date - f["last"]) > tol and not handoff:
                why.append(f"événement C du {e.event_date.date()} loin de la dernière date membre {f['last'].date()}, "
                           f"et {new} n'entre pas dans A juste après")
        ok = not why
        rows.append((old, new, f["first"], f["last"], "c_event", "verified" if ok else "rejected",
                     (f"C ticker_change {e.event_date.date()} ; prix de {new} depuis {first_px[new].date()} ; "
                      f"0 jour de chevauchement") if ok else "; ".join(why)))
    return pd.DataFrame(rows, columns=COLUMNS)


def propose_chain_aliases(snaps: pd.Series, iv: pd.DataFrame, md: pd.DataFrame, prices: pd.DataFrame,
                          calendar: pd.DatetimeIndex, skip: set[str], tol_days: int = 10,
                          max_sessions: int = 3) -> pd.DataFrame:
    """Cas 5 et 6 : un ticker X sort un jour d, un ticker Y entre dans les `max_sessions` séances suivantes,
    et C décrit Y comme UN SEUL intervalle couvrant X puis Y (même société sous deux noms).

    Preuve forte (`verified`) : la date d'entrée de X dans A est réelle (non tronquée) ET égale à
    l'entrée de C, à `tol_days` près. Preuve faible (`proposed`) : l'entrée de X est tronquée au début
    d'A ; la même preuve valide aussi un REMPLACEMENT le même jour (ex. BEAM racheté, UAA entré), donc
    Ayman doit confirmer. Ne concerne que les tickers sans aucun prix, absents de `skip`.
    """
    tol, pos = pd.Timedelta(days=tol_days), {d: i for i, d in enumerate(calendar)}
    facts, ivl = _ticker_facts(md), membership_intervals(snaps)
    a0, end = snaps.index[0], calendar[-1]
    first_px = prices.groupby("ticker")["date"].min()
    days_of = md.groupby("ticker")["date"].apply(set)
    rows = []
    for x in facts.index[(facts["priced"] == 0) & (facts["last"] < end)]:
        if x in skip:
            continue
        f = facts.loc[x]
        stay = ivl[(ivl.ticker == x) & (ivl.a_in <= f["last"]) & (ivl.a_out.isna() | (ivl.a_out > f["last"]))]
        if stay.empty:
            continue
        a_in, truncated = stay.a_in.iloc[0], stay.a_in.iloc[0] == a0
        succ = [y for y in facts.index if y != x and facts.loc[y, "first"] > f["last"]
                and pos.get(facts.loc[y, "first"], 10**9) - pos[f["last"]] <= max_sessions]
        good = []
        for y in succ:
            y_out = pd.NaT if facts.loc[y, "last"] >= end else facts.loc[y, "last"] + pd.Timedelta(days=1)
            for c in iv[iv.symbol == y].itertuples():
                in_ok = c._3 <= a0 + tol if truncated else abs(c._3 - a_in) <= tol  # opt-in
                out_ok = (pd.isna(c._4) and pd.isna(y_out)) or (
                    pd.notna(c._4) and pd.notna(y_out) and abs(c._4 - y_out) <= tol)  # opt-out
                if in_ok and out_ok and y in first_px.index and first_px[y] <= f["first"] + tol \
                        and not (days_of[x] & days_of[y]):
                    good.append((y, c.name))
                    break
        if len(good) == 1:
            y, nm = good[0]
            strong = not truncated
            rows.append((x, y, f["first"], f["last"], "date_chain", "verified" if strong else "proposed",
                         (f"X sort le {f['last'].date()}, {y} ({nm}) entre aussitôt ; C : un seul intervalle pour {y} ; "
                          + (f"entrée d'A {a_in.date()} = entrée C (preuve forte)" if strong else
                             "entrée d'A tronquée (preuve faible : un remplacement le même jour donnerait le même signal)"))))
    out = pd.DataFrame(rows, columns=COLUMNS)
    # Deux anciens tickers qui visent le même nouveau : l'un des deux au moins est un remplacement, pas un renommage.
    shared = out["price_symbol"].duplicated(keep=False)
    out.loc[shared, "status"] = "proposed"
    out.loc[shared, "evidence"] += " | ATTENTION : plusieurs prédécesseurs possibles pour ce symbole"
    return out


def _main() -> None:
    """`uv run python -m ialab.universe.aliases` : écrit config/ticker_aliases.csv (refuse d'écraser)."""
    from ialab.config import ROOT, load_config
    from ialab.universe.coverage import build_snapshots, load_universe_prices, member_days, trading_calendar
    from ialab.universe.membership import latest_raw

    cfg = load_config()
    out = ROOT / "config" / "ticker_aliases.csv"
    if out.exists():
        raise FileExistsError(f"{out} existe déjà : il peut contenir des validations manuelles, on ne l'écrase pas")
    prices, _ = load_universe_prices(cfg)
    snaps, iv = build_snapshots(latest_raw(cfg, "fja05680_sp500_historical"),
                                latest_raw(cfg, "unliftedq_sp500_history"), cfg.universe.end)
    cal = trading_calendar(prices, cfg.universe.reference_ticker, pd.Timestamp(cfg.universe.start),
                           pd.Timestamp(cfg.universe.end))
    md = member_days(snaps, cal, prices)
    events = pd.read_csv(latest_raw(cfg, "unliftedq_events_us"), parse_dates=["event_date"])
    ev = propose_event_aliases(events, md, prices)
    ch = propose_chain_aliases(snaps, iv, md, prices, cal, skip=set(ev["ticker"]))
    pd.concat([ev, ch], ignore_index=True).to_csv(out, index=False, date_format="%Y-%m-%d")
    print(out)


if __name__ == "__main__":
    _main()
