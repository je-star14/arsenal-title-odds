"""Pick the time-decay, xG blend and shrinkage by forward-chained 1X2 log-loss.

For every match date in 2026-27 from 1 Sep onward, fit only on earlier matches
and score the predicted home/draw/away probabilities. Benchmarks: bookmaker
closing odds (market average, overround removed) and a no-skill base rate.
"""
import itertools
import numpy as np
import pandas as pd
from model import load, fit, rates, outcome_probs

d = load()
test = d[(d.Season == "2026-27") & (d.Date >= "2026-09-01")]
y = np.select([test.FTHG > test.FTAG, test.FTHG == test.FTAG], [0, 1], 2)

grid = list(itertools.product([0.001, 0.002, 0.003, 0.004, 0.008], [0.0, 0.5, 1.0], [0.5, 2.0]))
rows = []
for xi, xw, rg in grid:
    P = np.zeros((len(test), 3))
    for date, g in test.groupby("Date"):
        m = fit(d, date, xi, xw, rg)
        for k, r in zip(np.where(test.Date.to_numpy() == np.datetime64(date))[0], g.itertuples()):
            P[k] = outcome_probs(*rates(m, r.HomeTeam, r.AwayTeam))
    P /= P.sum(1, keepdims=True)
    rows.append((xi, xw, rg, -np.mean(np.log(P[np.arange(len(y)), y]))))

res = pd.DataFrame(rows, columns=["xi", "xg_weight", "ridge", "logloss"]).sort_values("logloss")
inv = 1 / test[["AvgCH", "AvgCD", "AvgCA"]].to_numpy()
mk = inv / inv.sum(1, keepdims=True)
base = np.bincount(y, minlength=3) / len(y)
print(res.head(8).to_string(index=False))
print(f"\nmatches scored: {len(test)}")
print(f"market closing odds log-loss: {-np.mean(np.log(mk[np.arange(len(y)), y])):.4f}")
print(f"base-rate (no skill) log-loss: {-np.mean(np.log(base[y])):.4f}")
res.to_csv(__file__.replace("validate.py", "../outputs/validation.csv"), index=False)
