"""How much should xG count against actual goals? Tested on past seasons.

xG comes from one source (FPL, see fpl_xg.py) for every season. Two recipes:
  current: xG only for the season being forecast, goals before that (as published)
  all:     xG for every season that has it
Rule, set before running: settings are picked on 2024-25 only and scored once on
2025-26. The published 50/50 mix stays unless another version clearly beats it there.
Every forecast is fitted on earlier matches only.
"""
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fpl_xg import add_fpl_xg
from config import PUBLISHED
from tune import OUT, load_all, losses, market, season_data

XIS = [0.0005, 0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.012, 0.016, 0.024]
RIDGES = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0]
XGW = [0.0, 0.25, 0.5, 0.75, 1.0]
OLD = (PUBLISHED[0], PUBLISHED[2])   # decay, ridge


def data(season, recipe):
    win, test = season_data(add_fpl_xg(load_all()), season)
    if recipe == "current":
        win = win.assign(**{c: win[c].where(win.Season == season) for c in ("HxG", "AxG")})
    return win, test


def job(a):
    season, recipe, xi, w, rg = a
    return a, losses(*data(season, recipe), xi, w, rg)


if __name__ == "__main__":
    with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as ex:
        grid = dict(ex.map(job, [("2024-25", r, x, w, g) for r in ("current", "all")
                                 for x, w, g in itertools.product(XIS, XGW, RIDGES)], chunksize=4))
        tuned = {}
        for rec in ("current", "all"):
            _, _, xi, w, g0 = min((k for k in grid if k[1] == rec), key=lambda k: grid[k].mean())
            best, ok = grid["2024-25", rec, xi, w, g0], []
            for g in RIDGES:  # strongest ridge within one standard error, as in tune.py
                diff = grid["2024-25", rec, xi, w, g] - best
                if diff.mean() <= diff.std(ddof=1) / len(diff) ** 0.5:
                    ok.append(g)
            tuned[rec] = (xi, w, max(ok))
            print(rec, "lowest:", (xi, w, g0), "chosen:", tuned[rec])
        versions = [("original settings", r, OLD[0], w, OLD[1]) for r in ("current", "all") for w in XGW]
        versions += [("tuned on 2024-25", r, *tuned[r]) for r in ("current", "all")]
        test = [ll for _, ll in ex.map(job, [("2025-26", *v[1:]) for v in versions])]
    ref = test[versions.index(("original settings", "current", OLD[0], 0.5, OLD[1]))]
    rows = []
    for v, ll in zip(versions, test):
        d = ll - ref
        rows.append((*v, grid["2024-25", *v[1:]].mean(), ll.mean(), d.mean(), d.std(ddof=1) / len(d) ** 0.5))
    m1, m2 = (market(data(s, "all")[1]) for s in ("2024-25", "2025-26"))
    rows.append(("bookmakers", "", np.nan, np.nan, np.nan, m1.mean(), m2.mean(), (m2 - ref).mean(),
                 (m2 - ref).std(ddof=1) / len(ref) ** 0.5))
    res = pd.DataFrame(rows, columns=["version", "xg_seasons", "decay", "xg_weight", "ridge", "tune_2024_25",
                                      "test_2025_26", "test_vs_published", "se_of_difference"])
    print(len(m1), "tuning matches,", len(m2), "test matches")
    print(res.round(4).to_string(index=False))
    res.to_csv(OUT / "xg_weight_test.csv", index=False)
