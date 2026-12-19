"""Does the full Dixon-Coles model forecast better than plain Poisson?

Our ratings already use Dixon and Coles' time decay. This adds their other
idea: one extra number, rho, that corrects the chances of 0-0, 1-0, 0-1 and 1-1.
rho is estimated after the ratings, from past scorelines only.

No leakage: each forecast is fitted on matches before that day, and settings are
picked on 2024-25 only, then scored once on 2025-26. The original settings are
scored on the same 2025-26 matches, which played no part in choosing them.
Both seasons use goals only (no xG in the data before 2026-27).
"""
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson

from model import fit, rates
from config import PUBLISHED
from tune import OUT, RIDGES, XIS, load_all, market, season_data

K = np.arange(13)


def low_score_factor(h, a, lh, la, rho):
    """Dixon-Coles correction: multiplies the chance of the four lowest scorelines."""
    return np.select([(h == 0) & (a == 0), (h == 0) & (a == 1), (h == 1) & (a == 0), (h == 1) & (a == 1)],
                     [1 - lh * la * rho, 1 + lh * rho, 1 + la * rho, 1 - rho], 1.0)


def fit_rho(df, ref, m, xi):
    df = df[df.Date < ref]
    i, j = df.HomeTeam.map(m["idx"]).to_numpy(), df.AwayTeam.map(m["idx"]).to_numpy()
    lh = np.exp(m["mu"] + m["home"] + m["att"][i] - m["def"][j])
    la = np.exp(m["mu"] + m["att"][j] - m["def"][i])
    h, a = df.FTHG.to_numpy(), df.FTAG.to_numpy()
    w = np.exp(-xi * (ref - df.Date).dt.days.to_numpy())

    def nll(r):
        return -np.sum(w * np.log(np.maximum(low_score_factor(h, a, lh, la, r), 1e-9)))
    return minimize_scalar(nll, bounds=(-0.2, 0.2), method="bounded").x


def score_grid(lh, la, rho=0.0):
    """Chance of every scoreline (home goals in rows, away goals in columns)."""
    h, a = np.meshgrid(K, K, indexing="ij")
    g = np.outer(poisson.pmf(K, lh), poisson.pmf(K, la)) * low_score_factor(h, a, lh, la, rho)
    return g / g.sum()


def losses_both(win, test, xi, xgw, ridge):
    """Per-match log loss for plain Poisson and Dixon-Coles, and the mean rho."""
    out, rhos = [], []
    for date, g in test.groupby("Date"):
        m = fit(win, date, xi, xgw, ridge)
        rho = fit_rho(win, date, m, xi)
        rhos.append(rho)
        for r in g.itertuples():
            row = []
            for q in (0.0, rho):
                p = score_grid(*rates(m, r.HomeTeam, r.AwayTeam), q)
                row.append(-np.log(np.tril(p, -1).sum() if r.FTHG > r.FTAG else
                                   np.trace(p) if r.FTHG == r.FTAG else np.triu(p, 1).sum()))
            out.append(row)
    return np.array(out).T, np.mean(rhos)


def pick(grid, k):
    """Best decay, then the strongest ridge within one standard error (as in tune.py)."""
    xi, r0 = min(grid, key=lambda s: grid[s][k].mean())
    ok = []
    for r in RIDGES:
        diff = grid[xi, r][k] - grid[xi, r0][k]
        if diff.mean() <= diff.std(ddof=1) / len(diff) ** 0.5:
            ok.append(r)
    return xi, max(ok)


if __name__ == "__main__":
    d = load_all()
    (w1, t1), (w2, t2) = season_data(d, "2024-25"), season_data(d, "2025-26")
    grid = {s: losses_both(w1, t1, s[0], 0.0, s[1])[0] for s in itertools.product(XIS, RIDGES)}
    old = (PUBLISHED[0], PUBLISHED[2])   # decay, ridge
    base = losses_both(w2, t2, old[0], 0.0, old[1])
    rows = []
    for k, name in enumerate(("Poisson", "Dixon-Coles")):
        for lab, s in (("original", old), ("tuned on 2024-25", pick(grid, k))):
            ll, rho = losses_both(w2, t2, s[0], 0.0, s[1])
            diff = ll[k] - base[0][0]
            rows.append((name, lab, *s, rho if k else 0.0, grid[s][k].mean(), ll[k].mean(),
                         diff.mean(), diff.std(ddof=1) / len(diff) ** 0.5))
    rows.append(("Bookmakers", "", np.nan, np.nan, np.nan, market(t1).mean(), market(t2).mean(),
                 (market(t2) - base[0][0]).mean(), (market(t2) - base[0][0]).std(ddof=1) / len(t2) ** 0.5))
    res = pd.DataFrame(rows, columns=["model", "settings", "decay", "ridge", "mean_rho", "tune_2024_25",
                                      "test_2025_26", "test_vs_original_poisson", "se_of_difference"])
    print(len(t1), "tuning matches,", len(t2), "test matches")
    print(res.round(4).to_string(index=False))
    res.to_csv(OUT / "dixon_coles_test.csv", index=False)
