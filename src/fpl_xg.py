"""Expected goals for every match from one source: Fantasy Premier League (FPL).

football-data.co.uk only has xG from 2026-27, and different providers use different
xG models, so the project uses FPL throughout. FPL publishes xG per player per
match, so adding up a team's players gives team xG for past seasons too.
Finished seasons come from the vaastav/Fantasy-Premier-League archive, the
current one from the official FPL API. FPL xG starts in gameweek 16 of 2022-23;
earlier matches are left blank and the model uses goals for them.

    python src/fpl_xg.py    writes data/raw/fpl_xg.csv
"""
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
ARCHIVE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{}/gws/merged_gw.csv"
API = "https://fantasy.premierleague.com/api/"
PAST, CURRENT = ["2022-23", "2023-24", "2024-25", "2025-26"], "2026-27"
NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Sheffield Utd": "Sheffield United",
         "Coventry City": "Coventry", "Hull City": "Hull", "Ipswich Town": "Ipswich"}


def get(url):
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90) as r:
        return r.read()


def past(season):
    f = RAW / "fpl" / f"merged_gw_{season}.csv"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(get(ARCHIVE.format(season)))
    p = pd.read_csv(f, usecols=["element", "fixture", "team", "was_home", "expected_goals", "GW"])
    p = p.drop_duplicates(["element", "fixture"])
    g = p.groupby(["fixture", "was_home"]).agg(team=("team", lambda s: s.mode()[0]), xg=("expected_goals", "sum"),
                                               gw=("GW", "first")).unstack()
    out = pd.DataFrame({"HomeTeam": g["team"][True], "AwayTeam": g["team"][False],
                        "HxG": g["xg"][True], "AxG": g["xg"][False]})
    if season == "2022-23":
        out.loc[g["gw"][True] < 16, ["HxG", "AxG"]] = np.nan
    return out.assign(Season=season)


def current():
    boot, fixtures = json.loads(get(API + "bootstrap-static/")), json.loads(get(API + "fixtures/"))
    team = {t["id"]: t["name"] for t in boot["teams"]}
    club, xg = {e["id"]: e["team"] for e in boot["elements"]}, {}
    for gw in sorted({f["event"] for f in fixtures if f["finished"]}):
        fx = {f["id"]: f for f in fixtures if f["event"] == gw}
        for e in json.loads(get(API + f"event/{gw}/live/"))["elements"]:
            v = float(e["stats"]["expected_goals"])
            if v == 0:
                continue
            played = [x["fixture"] for x in e["explain"]]
            assert len(played) == 1, f"gameweek {gw}: player {e['id']} has {len(played)} fixtures"
            f = fx[played[0]]
            side = club[e["id"]]
            if side not in (f["team_h"], f["team_a"]):  # changed club since: look up which side he played for
                h = next(h for h in json.loads(get(API + f"element-summary/{e['id']}/"))["history"] if h["fixture"] == f["id"])
                side = f["team_h"] if h["was_home"] else f["team_a"]
            xg[f["id"], side] = xg.get((f["id"], side), 0) + v
    rows = [(team[f["team_h"]], team[f["team_a"]], xg.get((f["id"], f["team_h"]), 0), xg.get((f["id"], f["team_a"]), 0))
            for f in fixtures if f["finished"]]
    return pd.DataFrame(rows, columns=["HomeTeam", "AwayTeam", "HxG", "AxG"]).assign(Season=CURRENT)


def add_fpl_xg(d, only=None):
    """Replace HxG/AxG with the FPL figures, for every season or just the one named."""
    x = pd.read_csv(RAW / "fpl_xg.csv")
    if only:
        x = x[x.Season == only]
    out = d.drop(columns=["HxG", "AxG"], errors="ignore").merge(
        x, on=["Season", "HomeTeam", "AwayTeam"], how="left", validate="one_to_one")
    assert len(out) == len(d)
    return out


if __name__ == "__main__":
    x = pd.concat([past(s) for s in PAST] + [current()], ignore_index=True)
    x[["HomeTeam", "AwayTeam"]] = x[["HomeTeam", "AwayTeam"]].replace(NAMES)
    x.to_csv(RAW / "fpl_xg.csv", index=False)
    print(x.groupby("Season").HxG.agg(["size", "count", "mean"]).round(2))
