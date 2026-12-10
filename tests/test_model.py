"""Model and simulator checks on a small synthetic league (no downloaded data needed)."""
import numpy as np
import pandas as pd
import pytest

from dixon_coles import score_grid
from model import fit, outcome_probs, rates, simulate, table

TEAMS = ["A", "B", "C", "D"]
TRUE_ATT = {"A": 0.4, "B": 0.1, "C": -0.1, "D": -0.4}
TRUE_DEF = {"A": 0.3, "B": 0.1, "C": -0.1, "D": -0.3}


def synthetic(n_rounds=40, seed=1):
    rng = np.random.default_rng(seed)
    rows, day = [], pd.Timestamp("2025-01-01")
    for _ in range(n_rounds):
        for h in TEAMS:
            for a in TEAMS:
                if h == a:
                    continue
                lh = np.exp(0.2 + 0.25 + TRUE_ATT[h] - TRUE_DEF[a])
                la = np.exp(0.2 + TRUE_ATT[a] - TRUE_DEF[h])
                rows.append((day, h, a, rng.poisson(lh), rng.poisson(la)))
        day += pd.Timedelta(days=7)
    return pd.DataFrame(rows, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])


@pytest.fixture(scope="module")
def fitted():
    d = synthetic()
    return fit(d, d.Date.max() + pd.Timedelta(days=1), xi=0.0, ridge=0.1)


def test_fit_recovers_team_order_and_home_advantage(fitted):
    att = dict(zip(fitted["teams"], fitted["att"]))
    dfn = dict(zip(fitted["teams"], fitted["def"]))
    assert sorted(TEAMS, key=att.get, reverse=True) == TEAMS
    assert sorted(TEAMS, key=dfn.get, reverse=True) == TEAMS
    assert 0.1 < fitted["home"] < 0.4


def test_outcome_probs_sum_to_one(fitted):
    p = outcome_probs(*rates(fitted, "A", "D"))
    assert sum(p) == pytest.approx(1, abs=1e-3)  # scorelines above 12 goals are cut off
    assert p[0] > p[2]  # strong home side favoured


def test_table_points():
    played = pd.DataFrame({"HomeTeam": ["A", "B"], "AwayTeam": ["B", "A"], "FTHG": [2, 1], "FTAG": [0, 1]})
    pts, gd, gf = table(played, ["A", "B"])
    assert list(pts) == [4, 1] and list(gd) == [2, -2] and list(gf) == [3, 1]


def test_simulate_same_seed_same_future(fitted):
    d = synthetic(n_rounds=1)
    played = d.iloc[:6]
    t1, p1, w1, n1 = simulate(fitted, played, n_sims=2000, seed=3)
    t2, p2, w2, n2 = simulate(fitted, played, n_sims=2000, seed=3)
    assert n1 == 12 - 6
    assert np.array_equal(p1, p2) and np.array_equal(w1, w2)
    assert np.bincount(w1, minlength=4).argmax() == t1.index("A")


def test_extra_win_raises_title_chance(fitted):
    """Common random numbers: turning a past draw into a win can only help that team."""
    d = synthetic(n_rounds=1)
    played = d.iloc[:6].copy()
    played.loc[played.index[0], ["FTHG", "FTAG"]] = [1, 1]
    flipped = played.copy()
    flipped.loc[flipped.index[0], ["FTHG", "FTAG"]] = [2, 1]
    team = played.HomeTeam.iloc[0]
    t, _, w0, _ = simulate(fitted, played, n_sims=5000, seed=7)
    _, _, w1, _ = simulate(fitted, flipped, n_sims=5000, seed=7)
    assert np.mean(w1 == t.index(team)) >= np.mean(w0 == t.index(team))


def test_dixon_coles_grid_matches_poisson_at_zero_and_adds_draws_when_rho_is_negative():
    home, draw, away = outcome_probs(1.5, 1.1)
    g0, g1 = score_grid(1.5, 1.1), score_grid(1.5, 1.1, rho=-0.1)
    assert g0.sum() == pytest.approx(1) and g1.sum() == pytest.approx(1)
    assert np.trace(g0) == pytest.approx(draw, abs=1e-6)
    assert np.tril(g0, -1).sum() == pytest.approx(home, abs=1e-6)
    assert np.trace(g1) > np.trace(g0)
