"""Tests du backtest (D20). Données SYNTHÉTIQUES à réponse connue : jamais utilisées pour un résultat."""
import numpy as np
import pandas as pd
import pytest

from ialab.backtest.portfolio import BENCH, backtest, net_returns, price_ratios, run_strategy, summary_table, target_weights
from ialab.config import BacktestConfig
from test_zoo import CAL, SPLIT

BC = BacktestConfig(top_fraction=0.25, cost_bps=2.0, cost_sensitivity_bps=[2.0, 10.0, 20.0], days_per_year=252,
               smooth_days=[3], buffer_fractions=[0.5], significance_t=2.8, hold_days=[8], hold_buffer=0.5,
               agreement_lambdas=[1.0], agreement_holds=[3], extremity_buckets=4)
LAG, HOLD = 1, 3


def _growth(rets, T):
    """Prix à croissance quotidienne constante par titre : le meilleur titre est connu d'avance."""
    return np.cumprod(np.tile(1 + np.asarray(rets), (T, 1)), axis=0)


def _strategy(adj, S, scheme="egal", frac=0.25, n_sig=30):
    W = target_weights(S[:n_sig], frac, scheme)
    return run_strategy(W, price_ratios(adj, 0, n_sig, LAG, HOLD), LAG, HOLD)


def test_weights_top_decile_equal_and_rank_never_negative():
    s = np.array([[0.9, 0.1, 0.5, np.nan, 0.7, 0.3, 0.8, 0.2, 0.6, 0.4]])  # 9 scores valides : k = ceil(0,2 x 9) = 2
    eq, rk, un = (target_weights(s, 0.2, k)[0] for k in ("egal", "rang", "univers"))
    assert eq[0] == eq[6] == 0.5 and eq.sum() == 1 and np.count_nonzero(eq) == 2
    assert rk[0] == pytest.approx(2 / 3) and rk[6] == pytest.approx(1 / 3) and rk.sum() == pytest.approx(1)
    assert un[3] == 0 and np.allclose(un[[0, 1, 2]], 1 / 9) and (eq >= 0).all() and (rk >= 0).all()  # jamais de vente à découvert


def test_constant_best_stock_earns_its_return_with_no_turnover_and_no_cost():
    adj = _growth([0.01, 0.02, 0.03, 0.04], 60)
    df = _strategy(adj, np.tile([0.1, 0.2, 0.3, 0.4], (60, 1)))
    assert np.allclose(df["brut"], 0.04) and np.allclose(df["rotation"], 0) and (df["ecarte"] == 0).all()
    assert np.allclose(net_returns(df, 20, HOLD), df["brut"])  # rien n'est échangé : aucun coût


def test_full_replacement_costs_two_times_bps_over_hold():
    adj = _growth([0.01, 0.02, 0.03, 0.04], 60)
    # Le meilleur titre change à chaque signal ; avec hold = 3, un même sous-portefeuille alterne entre deux titres
    S = np.array([[0, 0, 0, 1.0] if (t // HOLD) % 2 == 0 else [0, 0, 1.0, 0] for t in range(60)])
    df = _strategy(adj, S)
    assert np.allclose(df["rotation"], 2)  # tout vendre (1) et tout racheter (1)
    assert np.allclose(df["brut"] - net_returns(df, 10, HOLD), 10 * 1e-4 * 2 / HOLD)


def test_entry_is_one_session_after_signal_so_the_entry_day_jump_is_not_earned():
    T, J = 40, 20  # le titre 0 saute de +50 % à la clôture J ; un seul titre, toujours choisi
    adj = np.ones((T, 2)); adj[J:, 0] = 1.5
    df = _strategy(adj, np.tile([1.0, 0.0], (T, 1)), frac=0.5, n_sig=25)
    g = df.set_index("u")["brut"]
    # Les 3 sous-portefeuilles entrés AVANT J gagnent le saut le jour J ; celui qui entre à la clôture J (signal J-1) ne le gagne pas.
    assert g[J] == pytest.approx(0.5) and g.drop(J).abs().max() == pytest.approx(0)


def test_missing_exit_price_drops_the_position_and_is_reported_not_hidden():
    adj = _growth([0.01, 0.02, 0.03, 0.04], 60); adj[40:, 3] = np.nan  # le meilleur titre disparaît (radié)
    df = _strategy(adj, np.tile([0.1, 0.2, 0.3, 0.4], (60, 1)), frac=0.5, n_sig=45)
    assert df["ecarte"].max() == pytest.approx(0.5) and df["ecarte"].min() == 0
    assert np.isfinite(df["brut"]).all()
    assert df["brut"].iloc[-1] < 0.04 - 1e-9  # sans le meilleur titre, le rendement baisse : l'effet se voit


def test_backtest_reads_no_price_after_the_lock_and_no_signal_after_dev_end():
    n = 6
    adj = pd.DataFrame(_growth(np.linspace(0.001, 0.006, n), len(CAL)), index=CAL, columns=[f"T{i}" for i in range(n)])
    adj.loc[adj.index > SPLIT.lock_start] *= 1e6  # piège : un prix absurde juste après la clôture de la période sous clé
    days = CAL[(CAL >= SPLIT.folds[0].test_start) & (CAL <= SPLIT.dev_end + pd.Timedelta(days=20))]  # scores jusque dans la période sous clé
    sc = pd.DataFrame([(d, c, i) for d in days for i, c in enumerate(adj.columns)], columns=["date", "ticker", "score"])
    res = backtest({"m": sc}, sc[["date", "ticker"]], adj, SPLIT, BC, LAG, HOLD, min_stocks=5)
    for key, df in res.items():
        assert df.index.max() <= SPLIT.lock_start + pd.Timedelta(days=1) and df["brut"].abs().max() < 0.01, key
    assert np.allclose(res[("m", "egal")]["brut"], 0.0055, atol=2e-5)  # k = ceil(0,25 x 6) = 2 : T5 (0,6 %) et T4 (0,5 %) ; la dérive des poids écarte de moins de 0,002 point
    tab = summary_table(res, BC, HOLD, vc_nw_lag=5)
    assert (BENCH, BENCH) in tab.index and tab.loc[("m", "egal"), "excès net vs univers (%/an)"] > 0


# --- D21 : contrôle de la rotation ---
from ialab.backtest.portfolio import buffered_weights, smooth_scores  # noqa: E402


def test_smoothing_never_reads_a_future_day_and_keeps_the_rank_scale():
    S = np.random.default_rng(0).normal(size=(12, 6)); S2 = S.copy(); S2[9:] = 99  # on change les jours 9 et suivants
    a, b = smooth_scores(S, 3), smooth_scores(S2, 3)
    assert np.allclose(a[:9], b[:9]) and not np.allclose(a[9], b[9])  # le jour 9 voit son propre jour, pas le 10
    assert np.nanmin(a) >= 1 / 6 - 1e-9 and np.nanmax(a) <= 1  # moyennes de rangs entre 1/n et 1
    S[4, 2] = np.nan
    assert np.isnan(smooth_scores(S, 3)[4, 2])  # pas de score aujourd'hui : pas de choix


def test_buffer_keeps_a_held_stock_inside_the_zone_and_sells_it_outside():
    n = 10  # k = ceil(0,2 x 10) = 2 ; zone de conservation = ceil(0,4 x 10) = 4 meilleurs ; hold = 1 : le précédent est la veille
    day = lambda *order: np.array([n - order.index(j) if j in order else 0 for j in range(n)], float)  # `order` = meilleurs d'abord
    S = np.array([day(0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
                  day(2, 3, 4, 0, 1, 5, 6, 7, 8, 9),   # 0 est 4e (dans la zone) : gardé ; 1 est 5e (hors zone) : vendu
                  day(2, 3, 4, 5, 0, 1, 6, 7, 8, 9)])  # 0 est 5e : vendu
    W = buffered_weights(S, 0.2, 0.4, hold=1)
    assert set(np.flatnonzero(W[0])) == {0, 1}
    assert set(np.flatnonzero(W[1])) == {0, 2}  # 0 gardé, place libre remplie par le meilleur restant
    assert set(np.flatnonzero(W[2])) == {2, 3} and np.allclose(W.sum(1), 1)


def test_buffer_lowers_turnover_on_noisy_scores():
    S = np.random.default_rng(1).normal(size=(200, 50))  # scores sans mémoire : rotation maximale sans marge
    turn = lambda W: np.abs(W[3:] - W[:-3]).sum(1).mean()
    assert turn(buffered_weights(S, 0.1, 0.3, hold=3)) < 0.8 * turn(target_weights(S, 0.1, "egal"))


def test_longer_hold_drops_the_last_signals_instead_of_reading_locked_prices():
    n = 6
    adj = pd.DataFrame(_growth(np.linspace(0.001, 0.006, n), len(CAL)), index=CAL, columns=[f"T{i}" for i in range(n)])
    adj.loc[adj.index > SPLIT.lock_start] *= 1e6
    days = CAL[(CAL >= SPLIT.folds[0].test_start) & (CAL <= SPLIT.dev_end)]
    sc = pd.DataFrame([(d, c, i) for d in days for i, c in enumerate(adj.columns)], columns=["date", "ticker", "score"])
    last = {h: backtest({"m": sc}, sc[["date", "ticker"]], adj, SPLIT, BC, LAG, h, min_stocks=5)[(BENCH, BENCH)].index.max() for h in (3, 5, 8)}
    assert last[5] == CAL[CAL.get_loc(SPLIT.dev_end) + LAG]  # horizon de la cible : aucun signal retiré
    assert last[3] == last[5] and last[8] < last[5]  # détention 8 : 3 derniers signaux retirés (sortie après la clé)
    assert all(d <= SPLIT.lock_start for d in last.values())


# --- D23 : accord entre modèles ---
from ialab.backtest.scores import agreement, agreement_scores, rankic_by_agreement  # noqa: E402
from ialab.models.zoo import ensemble  # noqa: E402


def _members(n_days=40, n=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=n_days), [f"T{i}" for i in range(n)]], names=["date", "ticker"]).to_frame(index=False)
    return {k: idx.assign(pred_mean=rng.normal(size=len(idx)) * scale) for k, scale in {"a": 1.0, "b": 50.0, "c": 0.1}.items()}  # échelles très différentes


def test_agreement_mean_is_the_ensemble_and_disagreement_is_the_spread_of_ranks():
    m = _members()
    agr = agreement(m)
    ens = ensemble(m)
    assert np.allclose(agr["moyenne"], ens["pred_mean"])  # lambda = 0 : exactement l'ensemble du D18
    lo, hi = agreement_scores(agr, [0.0, 1.0]).values()
    assert np.allclose(lo["score"], agr["moyenne"]) and (hi["score"] <= lo["score"] + 1e-12).all()  # le désaccord ne fait que baisser le score
    one = _members()["a"].assign(pred_mean=lambda d: d["ticker"].str[1:].astype(float))
    assert np.allclose(agreement({"a": one, "b": one})["desaccord"], 0)  # deux modèles identiques : aucun désaccord


def test_rankic_by_agreement_separates_a_reliable_group_from_a_random_one():
    rng = np.random.default_rng(3)
    d = _members(n_days=30, n=90)["a"][["date", "ticker"]]
    d["desaccord"] = np.tile(np.repeat([0.0, 1.0, 2.0], 30), 30)  # tiers 0 : accord fort ; tiers 2 : accord faible
    truth = rng.normal(size=len(d))
    d["moyenne"] = np.where(d["desaccord"] == 0, truth, rng.normal(size=len(d)))  # le score n'est informatif que là où les modèles s'accordent
    ic = rankic_by_agreement(d, d.assign(ret=truth), "ret", min_stocks=10)
    assert ic[0].mean() > 0.99 and abs(ic[2].mean()) < 0.35 and ic.shape[1] == 3


# --- D24 : extrémité du score ---
from ialab.backtest.scores import excess_by_bucket  # noqa: E402


def test_excess_by_bucket_is_demeaned_per_day_and_ordered_like_a_perfect_signal():
    d = _members(n_days=20, n=80)["a"][["date", "ticker"]]
    d["moyenne"] = np.tile(np.arange(80) / 80, 20)  # classement parfait connu
    pan = d.assign(ret=d["moyenne"] * 0.1 + np.repeat(np.linspace(0, 1, 20), 80))  # + un niveau de marché qui change chaque jour
    ex = excess_by_bucket(d.assign(desaccord=0.0), pan, "ret", min_stocks=10, buckets=4)
    assert ex.shape == (20, 4) and ex.mean(axis=1).abs().max() < 0.002  # niveau de marché retiré : il reste le signal seul, de moyenne ~0
    assert (ex.diff(axis=1).iloc[:, 1:] > 0).all().all()  # tranche mieux classée = meilleur excès


def test_rankic_by_extremity_finds_a_signal_that_only_lives_in_the_tails():
    rng = np.random.default_rng(5)
    d = _members(n_days=30, n=90)["a"][["date", "ticker"]]
    d["moyenne"] = np.tile(np.arange(90) / 90, 30)
    ret = np.where((d["moyenne"] < 0.2) | (d["moyenne"] > 0.8), d["moyenne"], rng.normal(size=len(d)))  # informatif aux queues seulement
    ic = rankic_by_agreement(d.assign(desaccord=0.0), d.assign(ret=ret), "ret", min_stocks=10, by="extremite")
    assert ic[2].mean() > 0.9 and abs(ic[0].mean()) < 0.35  # tiers le plus extrême : très informatif ; tiers du milieu : bruit
