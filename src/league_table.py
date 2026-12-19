"""Title chance for all 20 teams from the actual results, published and tuned settings."""

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, FORECAST_DATE, OUT, PUBLISHED, TUNED
from model import fit, load, simulate, table

NOW = pd.Timestamp(FORECAST_DATE)
SETTINGS = {"published": PUBLISHED, "tuned": TUNED}

d = load()
played = d[(d.Season == CURRENT_SEASON) & (d.Date < NOW)]
out = None
for name, s in SETTINGS.items():
    teams, pts, win, _ = simulate(fit(d, NOW, *s), played)
    if out is None:
        now, gd, _ = table(played, teams)
        games = [((played.HomeTeam == t) | (played.AwayTeam == t)).sum() for t in teams]
        out = pd.DataFrame({"team": teams, "played": games, "points": now.astype(int), "goal_diff": gd.astype(int)})
    out[f"exp_final_pts_{name}"] = pts.mean(0).round(1)
    out[f"title_%_{name}"] = 100 * np.bincount(win, minlength=len(teams)) / len(win)
out = out.sort_values(["title_%_tuned", "exp_final_pts_tuned"], ascending=False)
out.to_csv(OUT / "league_title_chances.csv", index=False)
print(out.to_string(index=False))
