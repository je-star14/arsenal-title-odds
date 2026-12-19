"""One-off check of the frozen model on Premier League seasons no choice was based on.

    python src/unseen_check.py

Rule, written down before running (11 Dec 2026):
- Frozen settings: decay 0.002 a day, ridge 2.0, plain Poisson.
  Dixon-Coles at the same settings is scored alongside it.
- Test seasons: 2022-23 (asked for) and 2023-24. No setting was picked or
  scored on either. Each match from 1 September is forecast from matches
  before that day, in a three-season window (so 2020-21 and 2021-22 are needed).
- First run: goals only. Second run (added 11 Dec 2026, settings unchanged):
  the published recipe, 50/50 goals and FPL expected goals for the test
  season's own matches. 2023-24 has FPL xG for every match; 2022-23 only from
  gameweek 16, so its earlier matches use goals.
- Scored once and reported whatever it says. Nothing is re-tuned on it.
- It "holds up" if it clearly beats a third each (1.0986) and lands near its
  2025-26 score (1.0276), with the bookmakers as the reference point.
"""
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

import model
from dixon_coles import losses_both
from fpl_xg import add_fpl_xg
from tune import COLS, OUT, market

ORDER = ["2020-21", "2021-22", "2022-23", "2023-24"]
from config import PUBLISHED

FROZEN = (PUBLISHED[0], PUBLISHED[2])   # decay, ridge
XG_WEIGHT = PUBLISHED[1]


def code(s):
    return f"{s[2:4]}{s[5:7]}"


def load():
    fr = []
    for s in ORDER:
        f = model.RAW / f"E0_{code(s)}.csv"
        if not f.exists():
            url = f"https://www.football-data.co.uk/mmz4281/{code(s)}/E0.csv"
            with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                f.write_bytes(r.read())
        fr.append(pd.read_csv(f, encoding="utf-8-sig", usecols=lambda c: c in COLS).assign(Season=s))
    d = pd.concat(fr, ignore_index=True)
    d["Date"] = pd.to_datetime(d.Date, dayfirst=True)
    return d.sort_values("Date").reset_index(drop=True)


if __name__ == "__main__":
    d = load()
    rows = []
    for s in ("2022-23", "2023-24"):
        i = ORDER.index(s)
        for recipe, xgw in (("goals only", 0.0), ("published (50/50 FPL xG)", XG_WEIGHT)):
            dd = add_fpl_xg(d, only=s) if xgw else d.assign(HxG=np.nan, AxG=np.nan)
            win = dd[dd.Season.isin(ORDER[i - 2:i + 1])]
            test = win[(win.Season == s) & (win.Date >= f"{s[:4]}-09-01")]
            ll, rho = losses_both(win, test, FROZEN[0], xgw, FROZEN[1])
            mk = market(test)
            diff = ll[0] - mk
            rows.append((s, recipe, len(test), int(test.HxG.notna().sum()), ll[0].mean(), ll[1].mean(), rho,
                         mk.mean(), np.log(3), diff.mean(), diff.std(ddof=1) / len(diff) ** 0.5))
    res = pd.DataFrame(rows, columns=["season", "recipe", "matches", "matches_with_xg", "poisson", "dixon_coles",
                                      "mean_rho", "bookmakers", "third_each", "poisson_minus_bookmakers",
                                      "se_of_difference"])
    res["typical_chance_model_%"] = 100 * np.exp(-res.poisson)
    res["typical_chance_bookmakers_%"] = 100 * np.exp(-res.bookmakers)
    print(res.round(4).to_string(index=False))
    res.to_csv(OUT / "unseen_season_check.csv", index=False)
