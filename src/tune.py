"""Tune the model on past seasons, then score it once on 2026-27.

Step 1 (tune): time decay and ridge, on next-matchday forecasts for 2024-25 and
2025-26. Every forecast is fitted on earlier matches only. Decay is the best
scorer; ridge is the strongest one within one standard error of the best
(paired by match), because the scores are nearly flat.
Step 2 (xG): the model uses xG for 2026-27 only, so its weight is picked on that
season's matches before 1 Nov, with step 1's settings fixed.
Step 3 (test): matches from 1 Nov 2026 pick nothing. They only score the result.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import model
from fpl_xg import add_fpl_xg
from model import fit, outcome_probs, rates

OUT = Path(__file__).resolve().parents[1] / "outputs"
ORDER = ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HxG", "AxG", "AvgCH", "AvgCD", "AvgCA"]
XIS = [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.006]
RIDGES = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
XGW = [0.0, 0.25, 0.5, 0.75, 1.0]
OLD = (0.002, 0.5, 2.0)
SPLIT = pd.Timestamp("2026-11-01")


def load_all():
    fr = []
    for s in ORDER:
        f = model.RAW / f"E0_{s[2:4]}{s[5:7]}.csv"
        fr.append(pd.read_csv(f, encoding="utf-8-sig", usecols=lambda c: c in COLS).assign(Season=s))
    d = pd.concat(fr, ignore_index=True)
    d["Date"] = pd.to_datetime(d.Date, dayfirst=True)
    return add_fpl_xg(d, only="2026-27").sort_values("Date").reset_index(drop=True)


def season_data(d, season):
    """Three-season window ending in `season`, and its matches from 1 September."""
    i = ORDER.index(season)
    win = d[d.Season.isin(ORDER[i - 2:i + 1])]
    return win, win[(win.Season == season) & (win.Date >= f"{season[:4]}-09-01")]


def losses(win, test, xi, xgw, ridge):
    """Log loss of each match, each forecast from matches before that day."""
    out = []
    for date, g in test.groupby("Date"):
        m = fit(win, date, xi, xgw, ridge)
        for r in g.itertuples():
            p = np.array(outcome_probs(*rates(m, r.HomeTeam, r.AwayTeam)))
            y = 0 if r.FTHG > r.FTAG else 1 if r.FTHG == r.FTAG else 2
            out.append(-np.log(p[y] / p.sum()))
    return np.array(out)


def market(test):
    inv = 1 / test[["AvgCH", "AvgCD", "AvgCA"]].to_numpy()
    y = np.select([test.FTHG > test.FTAG, test.FTHG == test.FTAG], [0, 1], 2)
    return -np.log((inv / inv.sum(1, keepdims=True))[np.arange(len(y)), y])


if __name__ == "__main__":
    d = load_all()
    tune = [season_data(d, s) for s in ("2024-25", "2025-26")]
    rows, per_match = [], {}
    for xi, rg in itertools.product(XIS, RIDGES):
        a, b = (losses(w, t, xi, 0.0, rg) for w, t in tune)
        per_match[xi, rg] = np.r_[a, b]
        rows.append(("decay+ridge", xi, 0.0, rg, np.r_[a, b].mean(), a.mean(), b.mean()))
    res = pd.DataFrame(rows, columns=["step", "xi", "xg_weight", "ridge", "logloss", "ll_2024_25", "ll_2025_26"])
    best = res.loc[res.logloss.idxmin()]
    xi = best.xi
    for r in RIDGES:  # ends on the strongest ridge within one standard error
        diff = per_match[xi, r] - per_match[xi, best.ridge]
        if diff.mean() <= diff.std(ddof=1) / len(diff) ** 0.5:
            rg = r
    print(res.pivot(index="xi", columns="ridge", values="logloss").round(4).to_string())
    print(f"tune matches {sum(len(t) for _, t in tune)}; lowest score at decay {xi}, ridge {best.ridge}; chosen ridge {rg}; "
         
          f"bookmakers {np.concatenate([market(t) for _, t in tune]).mean():.4f}")

    win, cur = season_data(d, "2026-27")
    early, late = cur[cur.Date < SPLIT], cur[cur.Date >= SPLIT]
    xg = {w: losses(win, early, xi, w, rg).mean() for w in XGW}
    w = min(xg, key=xg.get)
    print("xG weight on", len(early), "matches:", {k: round(v, 4) for k, v in xg.items()}, "->", w)
    xrows = [("xg_weight", xi, k, rg, v, np.nan, np.nan) for k, v in xg.items()]
    trows = [(lab, *s, losses(win, late, *s).mean(), np.nan, np.nan)
             for lab, s in (("test: tuned", (xi, w, rg)), ("test: previous settings", OLD))]
    trows.append(("test: bookmakers", np.nan, np.nan, np.nan, market(late).mean(), np.nan, np.nan))
    final = pd.DataFrame(xrows + trows, columns=res.columns)
    print("test matches", len(late)); print(final.tail(3).to_string(index=False))
    pd.concat([res, final]).to_csv(OUT / "tuning.csv", index=False)
