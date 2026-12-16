"""Title chance for all 20 teams from the actual results, published and tuned settings."""
from pathlib import Path

import numpy as np
import pandas as pd

from model import fit, load, simulate, table

NOW = pd.Timestamp("2026-12-15")   # day after the latest matches (14 Dec 2026)
SETTINGS = {"published": (0.002, 0.5, 2.0), "tuned": (0.004, 1.0, 2.0)}

d = load()
played = d[(d.Season == "2026-27") & (d.Date < NOW)]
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
out.to_csv(Path(__file__).resolve().parents[1] / "outputs" / "league_title_chances.csv", index=False)
print(out.to_string(index=False))
