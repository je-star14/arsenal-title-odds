"""Arsenal title chances: actual results vs 'what if Arsenal had won the draws'.

Ratings come from the real results (settings chosen in validate.py). The
counterfactuals change only the past results (each draw becomes a one-goal
Arsenal win), so every scenario is simulated on the same 50,000 futures.

    python src/scenarios.py          published settings
    python src/scenarios.py --tuned  settings from tune.py, separate output file
    python src/scenarios.py --dixon-coles  published settings plus the low-score correction
    python src/scenarios.py --football-data-xg  published settings, football-data's own xG
    python src/scenarios.py --xg-all            FPL xG for all three seasons, not just this one
"""
import sys

import numpy as np
import pandas as pd
from dixon_coles import fit_rho, score_grid
from config import CURRENT_SEASON, FORECAST_DATE, PUBLISHED, TUNED as TUNED_SETTINGS
from model import load, fit, simulate

TUNED, DC = "--tuned" in sys.argv, "--dixon-coles" in sys.argv
FD, XG_ALL = "--football-data-xg" in sys.argv, "--xg-all" in sys.argv
SUFFIX = "_tuned" * TUNED + "_dixon_coles" * DC + "_football_data_xg" * FD + "_xg_all" * XG_ALL
XI, XG_W, RIDGE = TUNED_SETTINGS if TUNED else PUBLISHED
NOW = pd.Timestamp(FORECAST_DATE)
d = load(xg="football-data" if FD else "fpl_all" if XG_ALL else "fpl")
season = d[d.Season == CURRENT_SEASON].copy()

GAMES = {  # (home, away): Arsenal one-goal win replacing the draw
    "Newcastle 2-2": ("Newcastle", "Arsenal", 2, 3),
    "Man City 2-2": ("Arsenal", "Man City", 3, 2),
    "Brentford 1-1": ("Brentford", "Arsenal", 1, 2),
    "Tottenham 1-1": ("Tottenham", "Arsenal", 1, 2),
}


def flip(df, names):
    df = df.copy()
    for nm in names:
        h, a, gh, ga = GAMES[nm]
        k = (df.HomeTeam == h) & (df.AwayTeam == a)
        assert k.sum() == 1
        df.loc[k, ["FTHG", "FTAG"]] = [gh, ga]
    return df


def run(label, played, m):
    grid = (lambda lh, la: score_grid(lh, la, m["rho"])) if DC else None
    teams, pts, win, nfix = simulate(m, played, grid=grid)
    ars, mci = teams.index("Arsenal"), teams.index("Man City")
    return {"scenario": label, "fixtures_left": nfix,
            "arsenal_pts_now": int(played.query("HomeTeam=='Arsenal'|AwayTeam=='Arsenal'").pipe(_pts, "Arsenal")),
            "city_pts_now": int(played.query("HomeTeam=='Man City'|AwayTeam=='Man City'").pipe(_pts, "Man City")),
            "arsenal_title_%": 100 * np.mean(win == ars),
            "city_title_%": 100 * np.mean(win == mci),
            "arsenal_exp_final_pts": pts[:, ars].mean(),
            "city_exp_final_pts": pts[:, mci].mean()}


def _pts(g, t):
    w = ((g.HomeTeam == t) & (g.FTHG > g.FTAG)) | ((g.AwayTeam == t) & (g.FTAG > g.FTHG))
    return 3 * w.sum() + (g.FTHG == g.FTAG).sum()


before = pd.Timestamp("2026-11-21")


def ratings(df, ref):
    m = fit(df, ref, XI, XG_W, RIDGE)
    if DC:
        m["rho"] = fit_rho(df, ref, m, XI)
    return m


m_before, m_now = ratings(d, before), ratings(d, NOW)
if DC:
    print("rho before / now:", round(m_before["rho"], 3), round(m_now["rho"], 3))

three = ["Newcastle 2-2", "Man City 2-2", "Tottenham 1-1"]
four = three + ["Brentford 1-1"]
rows = [
    run("Before Newcastle (21 Nov)", season[season.Date < before], m_before),
    run("Actual (now)", season, m_now),
    run("If Arsenal won the 3 (NEW, MCI, TOT)", flip(season, three), m_now),
    run("If Arsenal won all 4 (incl. Brentford)", flip(season, four), m_now),
]
for nm in four:
    rows.append(run(f"If Arsenal won only {nm}", flip(season, [nm]), m_now))

# sensitivity: let the ratings react to the counterfactual results too
d3 = pd.concat([d[d.Season != "2026-27"], flip(season, three)])
rows.append(run("Sensitivity: won the 3, ratings refit", flip(season, three), ratings(d3, NOW)))

# running total in date order: win Newcastle, then Man City too, then Brentford too (all four is above)
order = ["Newcastle 2-2", "Man City 2-2", "Brentford 1-1", "Tottenham 1-1"]
for k in (2, 3):
    rows.append(run("Running: won " + ", ".join(order[:k]), flip(season, order[:k]), m_now))

out = pd.DataFrame(rows).round(1)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
out.to_csv(__file__.replace("scenarios.py", f"../outputs/title_scenarios{SUFFIX}.csv"), index=False)

r = pd.DataFrame({"team": m_now["teams"], "attack": m_now["att"], "defence": m_now["def"]})
r["net"] = r.attack + r.defence
print("\nTop ratings now:\n", r.sort_values("net", ascending=False).head(6).round(3).to_string(index=False))
