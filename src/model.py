"""Team-strength model (time-weighted Poisson, Dixon-Coles style) and season simulator.

log(home goals rate) = mu + home + attack[home] - defence[away]
log(away goals rate) = mu        + attack[away] - defence[home]

Matches are weighted by exp(-xi * days_ago); a small ridge penalty keeps
ratings identifiable and shrinks teams with few matches toward average.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fpl_xg import add_fpl_xg

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


SEASONS = [("2023-24", "E0_2324.csv"), ("2024-25", "E0_2425.csv"),
           ("2025-26", "E0_2526.csv"), ("2026-27", "E0_2627.csv")]


def load(n_seasons=3, xg="fpl"):
    """Three seasons validated best (4 adds nothing; 2 is worse, partly because
    promoted Ipswich then has no Premier League history).
    xg: "fpl" (FPL xG for the current season, goals before), "fpl_all" (FPL xG for
    every season) or "football-data" (its own xG, current season only)."""
    frames = []
    for season, f in SEASONS[-n_seasons:]:
        frames.append(pd.read_csv(RAW / f, encoding="utf-8-sig").assign(Season=season))
    d = pd.concat(frames, ignore_index=True)
    d["Date"] = pd.to_datetime(d["Date"], dayfirst=True)
    if xg != "football-data":
        d = add_fpl_xg(d, only="2026-27" if xg == "fpl" else None)
    return d.sort_values("Date").reset_index(drop=True)


def fit(df, ref_date, xi, xg_weight=0.0, ridge=1.0):
    """Fit ratings on matches before ref_date. Targets blend goals and xG (current season only)."""
    df = df[df["Date"] < ref_date]
    teams = sorted(set(df.HomeTeam) | set(df.AwayTeam))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    h = df.HomeTeam.map(idx).to_numpy()
    a = df.AwayTeam.map(idx).to_numpy()
    yh = df.FTHG.to_numpy(float)
    ya = df.FTAG.to_numpy(float)
    if xg_weight > 0:
        has = df.HxG.notna().to_numpy()
        yh = np.where(has, (1 - xg_weight) * yh + xg_weight * df.HxG.fillna(0).to_numpy(), yh)
        ya = np.where(has, (1 - xg_weight) * ya + xg_weight * df.AxG.fillna(0).to_numpy(), ya)
    w = np.exp(-xi * (ref_date - df.Date).dt.days.to_numpy())

    def nll(p):
        mu, hm, att, dfn = p[0], p[1], p[2:2 + n], p[2 + n:]
        lh = mu + hm + att[h] - dfn[a]
        la = mu + att[a] - dfn[h]
        eh, ea = np.exp(lh), np.exp(la)
        f = -np.sum(w * (yh * lh - eh + ya * la - ea)) + ridge * (att @ att + dfn @ dfn)
        rh, ra = w * (yh - eh), w * (ya - ea)
        g = np.zeros_like(p)
        g[0] = -(rh.sum() + ra.sum())
        g[1] = -rh.sum()
        ga = -(np.bincount(h, rh, n) + np.bincount(a, ra, n)) + 2 * ridge * att
        gd = (np.bincount(a, rh, n) + np.bincount(h, ra, n)) + 2 * ridge * dfn
        g[2:2 + n], g[2 + n:] = ga, gd
        return f, g

    p0 = np.zeros(2 + 2 * n)
    p0[0] = np.log(max(np.average(np.r_[yh, ya], weights=np.r_[w, w]), 0.1))
    res = minimize(nll, p0, jac=True, method="L-BFGS-B")
    p = res.x
    return {"teams": teams, "idx": idx, "mu": p[0], "home": p[1],
            "att": p[2:2 + n], "def": p[2 + n:]}


def rates(m, home, away):
    i, j = m["idx"][home], m["idx"][away]
    lh = np.exp(m["mu"] + m["home"] + m["att"][i] - m["def"][j])
    la = np.exp(m["mu"] + m["att"][j] - m["def"][i])
    return lh, la


def outcome_probs(lh, la, kmax=12):
    k = np.arange(kmax + 1)
    from scipy.stats import poisson
    ph, pa = poisson.pmf(k, lh), poisson.pmf(k, la)
    grid = np.outer(ph, pa)
    return np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()


def table(played, teams):
    idx = {t: i for i, t in enumerate(teams)}
    pts = np.zeros(len(teams)); gd = np.zeros(len(teams)); gf = np.zeros(len(teams))
    for r in played.itertuples():
        i, j = idx[r.HomeTeam], idx[r.AwayTeam]
        gf[i] += r.FTHG; gf[j] += r.FTAG
        gd[i] += r.FTHG - r.FTAG; gd[j] += r.FTAG - r.FTHG
        if r.FTHG > r.FTAG: pts[i] += 3
        elif r.FTHG < r.FTAG: pts[j] += 3
        else: pts[i] += 1; pts[j] += 1
    return pts, gd, gf


def simulate(m, played, n_sims=50_000, seed=7, grid=None):
    """Simulate every unplayed fixture. Returns (teams, final points, title-winner index per sim).

    Same seed -> same simulated future, so scenarios that differ only in past
    results are compared on identical futures (common random numbers).
    grid: optional function (home rate, away rate) -> scoreline probabilities, used
    instead of independent Poisson (see dixon_coles.py).
    """
    teams = sorted(set(played.HomeTeam) | set(played.AwayTeam))
    idx = {t: i for i, t in enumerate(teams)}
    done = set(zip(played.HomeTeam, played.AwayTeam))
    fixtures = [(x, y) for x in teams for y in teams if x != y and (x, y) not in done]
    pts0, gd0, gf0 = table(played, teams)
    rng = np.random.default_rng(seed)
    lam = np.array([rates(m, x, y) for x, y in fixtures])
    if grid is None:
        gh = rng.poisson(lam[:, 0], size=(n_sims, len(fixtures)))
        ga = rng.poisson(lam[:, 1], size=(n_sims, len(fixtures)))
    else:
        gs = [grid(*r) for r in lam]
        cells = np.column_stack([rng.choice(g.size, n_sims, p=g.ravel()) for g in gs])
        gh, ga = np.divmod(cells, gs[0].shape[1])
    hi = np.array([idx[x] for x, _ in fixtures]); ai = np.array([idx[y] for _, y in fixtures])
    n = len(teams)
    pts = np.tile(pts0, (n_sims, 1)); gd = np.tile(gd0, (n_sims, 1)); gf = np.tile(gf0, (n_sims, 1))
    hp = np.where(gh > ga, 3, np.where(gh == ga, 1, 0))
    ap = np.where(ga > gh, 3, np.where(gh == ga, 1, 0))
    for k in range(len(fixtures)):
        pts[:, hi[k]] += hp[:, k]; pts[:, ai[k]] += ap[:, k]
        gd[:, hi[k]] += gh[:, k] - ga[:, k]; gd[:, ai[k]] += ga[:, k] - gh[:, k]
        gf[:, hi[k]] += gh[:, k]; gf[:, ai[k]] += ga[:, k]
    # Premier League tie-breaks: points, goal difference, goals scored (tiny jitter for exact ties)
    key = pts * 1e6 + (gd + 500) * 1e3 + gf + rng.random(pts.shape) * 1e-3
    return teams, pts, key.argmax(axis=1), len(fixtures)
