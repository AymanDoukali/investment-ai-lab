"""Tests du backtest (D20). Données SYNTHÉTIQUES à réponse connue : jamais utilisées pour un résultat."""
import numpy as np
import pandas as pd
import pytest

from ialab.backtest.portfolio import BENCH, backtest, net_returns, price_ratios, run_strategy, summary_table, target_weights
from ialab.config import BacktestConfig
from test_zoo import CAL, SPLIT

BC = BacktestConfig(top_fraction=0.25, cost_bps=2.0, cost_sensitivity_bps=[2.0, 10.0, 20.0], days_per_year=252)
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
