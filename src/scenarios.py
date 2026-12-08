"""Arsenal title chances: actual results vs 'what if Arsenal had won the draws'.

Ratings come from the real results (settings chosen in validate.py). The
counterfactuals change only the past results (each draw becomes a one-goal
Arsenal win), so every scenario is simulated on the same 50,000 futures.
"""
import numpy as np
import pandas as pd
from model import load, fit, simulate

XI, XG_W, RIDGE = 0.002, 0.5, 2.0
NOW = pd.Timestamp("2026-12-07")
d = load()
season = d[d.Season == "2026-27"].copy()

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
    teams, pts, win, nfix = simulate(m, played)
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
m_before = fit(d, before, XI, XG_W, RIDGE)
m_now = fit(d, NOW, XI, XG_W, RIDGE)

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
rows.append(run("Sensitivity: won the 3, ratings refit", flip(season, three), fit(d3, NOW, XI, XG_W, RIDGE)))

out = pd.DataFrame(rows).round(1)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
out.to_csv(__file__.replace("scenarios.py", "../outputs/title_scenarios.csv"), index=False)

r = pd.DataFrame({"team": m_now["teams"], "attack": m_now["att"], "defence": m_now["def"]})
r["net"] = r.attack + r.defence
print("\nTop ratings now:\n", r.sort_values("net", ascending=False).head(6).round(3).to_string(index=False))
