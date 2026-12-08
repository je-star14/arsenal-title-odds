"""Does extra free data make the match forecasts more accurate?

Design (no peeking): every forecast uses only information available before
kick-off. Any new weight or setting is chosen on the 2025-26 forecasts (tune
set, from 1 Sep) and then scored once on 2026-27 (test set, from 1 Sep).

Candidates, each compared with the base model:
  1. Elo ratings (ClubElo's method, rebuilt from results because
     api.clubelo.com was unreachable), blended with the base probabilities.
  2. Transfermarkt squad value as the starting point the ratings shrink toward.
  3. Betting-market ratings (from past closing odds) as that starting point:
     the free stand-in for pre-season title odds.
  4. FPL starting line-ups: how strong today's XI is against the team's usual XI.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
XI, XG_W, RIDGE = 0.002, 0.5, 2.0
TUNE, TEST = "2025-26", "2026-27"


# ---------------------------------------------------------------- data
def load_matches():
    fr = []
    for s in SEASONS:
        f = RAW / f"E0_{s[2:4]}{s[5:7]}.csv"
        fr.append(pd.read_csv(f, encoding="utf-8-sig").assign(Season=s))
    d = pd.concat(fr, ignore_index=True)
    d["Date"] = pd.to_datetime(d.Date, dayfirst=True)
    for c in ["HxG", "AxG"]:
        if c not in d:
            d[c] = np.nan
    d = d.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    d["y"] = np.select([d.FTHG > d.FTAG, d.FTHG == d.FTAG], [0, 1], 2)
    return d


def window(d, season):
    """The current season plus the two before it (3 seasons validated best)."""
    i = SEASONS.index(season)
    return d[d.Season.isin(SEASONS[max(0, i - 2):i + 1])]


# ---------------------------------------------------------------- model
def fit(df, ref, z=None, ridge=RIDGE):
    """Time-weighted Poisson ratings. If z (team -> covariate) is given, attack and
    defence shrink toward a*z and b*z (a, b estimated) instead of toward 0."""
    df = df[df.Date < ref]
    teams = sorted(set(df.HomeTeam) | set(df.AwayTeam) | (set(z) if z is not None else set()))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    h, a = df.HomeTeam.map(idx).to_numpy(), df.AwayTeam.map(idx).to_numpy()
    has = df.HxG.notna().to_numpy()
    yh = np.where(has, (1 - XG_W) * df.FTHG + XG_W * df.HxG.fillna(0), df.FTHG).astype(float)
    ya = np.where(has, (1 - XG_W) * df.FTAG + XG_W * df.AxG.fillna(0), df.FTAG).astype(float)
    w = np.exp(-XI * (ref - df.Date).dt.days.to_numpy())
    zz = np.zeros(n) if z is None else np.array([z.get(t, 0.0) for t in teams])
    use_z = z is not None

    def nll(p):
        mu, hm, att, dfn, ca, cd = p[0], p[1], p[2:2 + n], p[2 + n:2 + 2 * n], p[-2], p[-1]
        lh, la = mu + hm + att[h] - dfn[a], mu + att[a] - dfn[h]
        eh, ea = np.exp(lh), np.exp(la)
        ra_, rd_ = att - ca * zz, dfn - cd * zz
        f = -np.sum(w * (yh * lh - eh + ya * la - ea)) + ridge * (ra_ @ ra_ + rd_ @ rd_)
        rh, rA = w * (yh - eh), w * (ya - ea)
        g = np.zeros_like(p)
        g[0], g[1] = -(rh.sum() + rA.sum()), -rh.sum()
        g[2:2 + n] = -(np.bincount(h, rh, n) + np.bincount(a, rA, n)) + 2 * ridge * ra_
        g[2 + n:2 + 2 * n] = np.bincount(a, rh, n) + np.bincount(h, rA, n) + 2 * ridge * rd_
        if use_z:
            g[-2], g[-1] = -2 * ridge * ra_ @ zz, -2 * ridge * rd_ @ zz
        return f, g

    p0 = np.zeros(4 + 2 * n)
    p0[0] = np.log(np.average(np.r_[yh, ya], weights=np.r_[w, w]))
    p = minimize(nll, p0, jac=True, method="L-BFGS-B").x
    return dict(idx=idx, mu=p[0], home=p[1], att=p[2:2 + n], dfn=p[2 + n:2 + 2 * n])


def lam(m, ht, at):
    i, j = m["idx"][ht], m["idx"][at]
    return (np.exp(m["mu"] + m["home"] + m["att"][i] - m["dfn"][j]),
            np.exp(m["mu"] + m["att"][j] - m["dfn"][i]))


def probs(lh, la, k=np.arange(13)):
    g = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
    p = np.array([np.tril(g, -1).sum(), np.trace(g), np.triu(g, 1).sum()])
    return p / p.sum()


def logloss(P, y):
    return -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)))


def forecast(d, season, zfun=None, ridge=RIDGE):
    """Forward-chained forecasts for one season (from 1 Sep): refit before each match day."""
    tgt = d[(d.Season == season) & (d.Date >= f"{season[:4]}-09-01")]
    hist = window(d, season)
    L = np.zeros((len(tgt), 2))
    for date in tgt.Date.unique():
        date = pd.Timestamp(date)
        m = fit(hist, date, None if zfun is None else zfun(date, hist), ridge)
        for k in np.where(tgt.Date.to_numpy() == np.datetime64(date))[0]:
            r = tgt.iloc[k]
            L[k] = lam(m, r.HomeTeam, r.AwayTeam)
    return tgt, L


# ---------------------------------------------------------------- 1. Elo
def elo_ratings(d, K=20, hfa=65):
    """ClubElo-style Elo: K scaled by goal margin, ratings carried across seasons;
    promoted clubs enter at the average rating of the clubs they replace."""
    R, pre, last = {}, np.zeros((len(d), 2)), None
    for k, r in enumerate(d.itertuples()):
        if r.Season != last:
            teams = set(d[d.Season == r.Season].HomeTeam)
            gone = [t for t in R if t not in teams]
            entry = np.mean([R[t] for t in gone]) if gone else 1400.0
            R = {t: R.get(t, entry) for t in teams}
            last = r.Season
        rh, ra = R[r.HomeTeam], R[r.AwayTeam]
        pre[k] = rh, ra
        e = 1 / (1 + 10 ** (-(rh + hfa - ra) / 400))
        s = 1.0 if r.FTHG > r.FTAG else 0.5 if r.FTHG == r.FTAG else 0.0
        mult = np.sqrt(max(abs(r.FTHG - r.FTAG), 1))
        R[r.HomeTeam] = rh + K * mult * (s - e)
        R[r.AwayTeam] = ra - K * mult * (s - e)
    return pre


def ordered_logit(x, y):
    """P(away win), P(draw), P(home win) from an Elo difference: fit cut-points and slope."""
    def nll(p):
        b, c1, c2 = p[0], p[1], p[1] + np.exp(p[2])
        F1, F2 = 1 / (1 + np.exp(-(c1 - b * x))), 1 / (1 + np.exp(-(c2 - b * x)))
        P = np.c_[1 - F2, F2 - F1, F1]  # home, draw, away
        return -np.sum(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)))
    p = minimize(nll, [0.005, -0.5, 0.0], method="Nelder-Mead", options={"maxiter": 4000}).x

    def predict(xn):
        b, c1, c2 = p[0], p[1], p[1] + np.exp(p[2])
        F1, F2 = 1 / (1 + np.exp(-(c1 - b * xn))), 1 / (1 + np.exp(-(c2 - b * xn)))
        return np.c_[1 - F2, F2 - F1, F1]
    return predict


# ---------------------------------------------------------------- 2. squad value
TM_IDS = {"Arsenal": 11, "Aston Villa": 405, "Bournemouth": 989, "Brentford": 1148,
          "Brighton": 1237, "Burnley": 1132, "Chelsea": 631, "Coventry": 990,
          "Crystal Palace": 873, "Everton": 29, "Fulham": 931, "Hull": 3008, "Ipswich": 677,
          "Leeds": 399, "Leicester": 1003, "Liverpool": 31, "Luton": 1031, "Man City": 281,
          "Man United": 985, "Newcastle": 762, "Nott'm Forest": 703, "Sheffield United": 350,
          "Southampton": 180, "Sunderland": 289, "Tottenham": 148, "West Ham": 379, "Wolves": 543}


def squad_value_fn():
    v = pd.read_csv(RAW / "tm" / "player_valuations.csv.gz", parse_dates=["date"])
    v = v[v.current_club_id.isin(TM_IDS.values())].sort_values("date")
    inv = {i: t for t, i in TM_IDS.items()}
    cache = {}

    def z(date, hist):
        teams = sorted(set(hist.HomeTeam))  # every club in the 3-season window
        key = (date.year, date.month)  # monthly refresh is plenty
        if key not in cache:
            last = v[v.date < date].groupby("player_id").tail(1)
            last = last[last.date >= date - pd.Timedelta(days=550)]  # drop stale records
            cache[key] = last.groupby("current_club_id").market_value_in_eur.sum()
        val = np.log(np.array([cache[key].get(TM_IDS[t], np.nan) for t in teams]))
        val = np.where(np.isnan(val), np.nanmin(val), val)
        val = (val - val.mean()) / val.std()
        return dict(zip(teams, val))
    return z


# ---------------------------------------------------------------- 3. market ratings
def market_fn(d):
    """Team ratings implied by past closing odds (time-weighted ridge regression of
    the implied home-vs-away log-odds on team indicators)."""
    def z(date, hist):
        teams = sorted(set(hist.HomeTeam))  # every club in the 3-season window
        past = d[(d.Date < date) & (d.Date >= date - pd.Timedelta(days=730))].dropna(subset=["AvgCH", "AvgCA"])
        allt = sorted(set(past.HomeTeam) | set(past.AwayTeam) | set(teams))
        ix = {t: i for i, t in enumerate(allt)}
        X = np.zeros((len(past), len(allt) + 1))
        X[np.arange(len(past)), past.HomeTeam.map(ix)] = 1
        X[np.arange(len(past)), past.AwayTeam.map(ix)] = -1
        X[:, -1] = 1
        yv = np.log(past.AvgCA.to_numpy() / past.AvgCH.to_numpy())  # log(pH/pA)
        w = np.exp(-0.004 * (date - past.Date).dt.days.to_numpy())
        A = X.T @ (X * w[:, None]) + np.diag(np.r_[np.full(len(allt), 1.0), 0])
        beta = np.linalg.solve(A, X.T @ (w * yv))
        r = np.array([beta[ix[t]] for t in teams])
        r = (r - r.mean()) / r.std()
        return dict(zip(teams, r))
    return z


# ---------------------------------------------------------------- 4. FPL line-ups
FPL_NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Sheffield Utd": "Sheffield United",
             "Coventry City": "Coventry", "Hull City": "Hull", "Ipswich Town": "Ipswich"}


def lineup_strength():
    """For each team and match date: log(price of today's starting XI / average price
    of the XI over its previous 6 league games). Negative = weakened side."""
    rows = []
    for s in SEASONS[1:]:
        f = pd.read_csv(RAW / "fpl" / f"merged_gw_{s}.csv",
                        usecols=["team", "kickoff_time", "starts", "value", "minutes"])
        f["Date"] = pd.to_datetime(f.kickoff_time).dt.tz_localize(None).dt.normalize()
        f["team"] = f.team.replace(FPL_NAMES)
        st = f[f.starts == 1].groupby(["team", "Date"]).value.sum().reset_index()
        rows.append(st)
    st = pd.concat(rows).sort_values(["team", "Date"])
    st["base"] = st.groupby("team").value.transform(lambda s: s.shift(1).rolling(6, min_periods=3).mean())
    st["delta"] = np.log(st.value / st.base)
    return st.set_index(["team", "Date"]).delta


def lineup_adjust(L, tgt, LS, c, dd):
    dh = np.array([LS.get((t, dt), 0.0) for t, dt in zip(tgt.HomeTeam, tgt.Date)])
    da = np.array([LS.get((t, dt), 0.0) for t, dt in zip(tgt.AwayTeam, tgt.Date)])
    dh, da = np.nan_to_num(dh), np.nan_to_num(da)
    return np.c_[L[:, 0] * np.exp(c * dh - dd * da), L[:, 1] * np.exp(c * da - dd * dh)], dh, da


# ---------------------------------------------------------------- run
def main():
    d = load_matches()
    out = []
    P = lambda L: np.array([probs(*x) for x in L])

    base = {s: forecast(d, s) for s in (TUNE, TEST)}
    yT, yX = base[TUNE][0].y.to_numpy(), base[TEST][0].y.to_numpy()
    PbT, PbX = P(base[TUNE][1]), P(base[TEST][1])
    mk = lambda t: (lambda q: q / q.sum(1, keepdims=True))(1 / t[["AvgCH", "AvgCD", "AvgCA"]].to_numpy())
    out += [("Base model", logloss(PbT, yT), logloss(PbX, yX), "-"),
            ("Bookmaker closing odds (benchmark)", logloss(mk(base[TUNE][0]), yT), logloss(mk(base[TEST][0]), yX), "-")]

    # 1. Elo on its own, then blended
    best = None
    for K in (15, 20, 30):
        pre = elo_ratings(d, K)
        x = pre[:, 0] + 65 - pre[:, 1]
        dd = d.assign(x=x)
        fitT = dd[(dd.Season < TUNE)]
        fitX = dd[(dd.Season < TEST)]
        iT, iX = base[TUNE][0].index, base[TEST][0].index
        PeT = ordered_logit(fitT.x.to_numpy(), fitT.y.to_numpy())(dd.loc[iT, "x"].to_numpy())
        PeX = ordered_logit(fitX.x.to_numpy(), fitX.y.to_numpy())(dd.loc[iX, "x"].to_numpy())
        if best is None or logloss(PeT, yT) < best[0]:
            best = (logloss(PeT, yT), K, PeT, PeX)
    _, K, PeT, PeX = best
    out.append((f"Elo alone (K={K})", logloss(PeT, yT), logloss(PeX, yX), "K picked on tune"))
    ws = np.linspace(0, 1, 21)
    w = ws[np.argmin([logloss(a * PbT + (1 - a) * PeT, yT) for a in ws])]
    out.append(("Base + Elo blend", logloss(w * PbT + (1 - w) * PeT, yT),
                logloss(w * PbX + (1 - w) * PeX, yX), f"base weight {w:.2f}"))

    # 2 and 3. squad value / market ratings as the prior
    for name, zf in [("Squad value prior", squad_value_fn()), ("Market-odds prior", market_fn(d))]:
        res = {}
        for rg in (2.0, 5.0, 15.0):
            res[rg] = {s: forecast(d, s, zf, rg)[1] for s in (TUNE, TEST)}
        rg = min(res, key=lambda r: logloss(P(res[r][TUNE]), yT))
        out.append((name, logloss(P(res[rg][TUNE]), yT), logloss(P(res[rg][TEST]), yX), f"ridge {rg}"))

    # 4. FPL line-up strength (needs line-ups, out about an hour before kick-off)
    LS = lineup_strength()
    LT, LX = base[TUNE][1], base[TEST][1]

    def nll(p):
        A, dh, da = lineup_adjust(LT, base[TUNE][0], LS, *p)
        t = base[TUNE][0]
        return -np.sum(poisson.logpmf(t.FTHG, A[:, 0]) + poisson.logpmf(t.FTAG, A[:, 1]))
    c, dd_ = minimize(nll, [0.0, 0.0], method="Nelder-Mead").x
    AT, dhT, _ = lineup_adjust(LT, base[TUNE][0], LS, c, dd_)
    AX, dhX, _ = lineup_adjust(LX, base[TEST][0], LS, c, dd_)
    cov = np.mean(dhX != 0)
    out.append(("Base + FPL line-up strength", logloss(P(AT), yT), logloss(P(AX), yX),
                f"attack {c:.2f}, defence {dd_:.2f}, matched {cov:.0%}"))

    res = pd.DataFrame(out, columns=["model", "tune_2025_26", "test_2026_27", "note"])
    res["test_vs_base"] = res.test_2026_27 - res.test_2026_27.iloc[0]
    pd.set_option("display.width", 200)
    print(f"tune matches {len(yT)}, test matches {len(yX)}  (log-loss, lower is better)")
    print(res.round(4).to_string(index=False))
    res.to_csv(ROOT / "outputs" / "extra_data_tests.csv", index=False)

    # how noisy is a difference of this size? paired bootstrap on the test set
    rng = np.random.default_rng(1)
    lb = -np.log(PbX[np.arange(len(yX)), yX])
    for nm, Pm in [("Elo blend", w * PbX + (1 - w) * PeX), ("FPL line-ups", P(AX))]:
        lm = -np.log(Pm[np.arange(len(yX)), yX])
        bs = [np.mean((lm - lb)[i]) for i in rng.integers(0, len(yX), (5000, len(yX)))]
        print(f"{nm}: share of bootstrap resamples where it beats base = {np.mean(np.array(bs) < 0):.0%}")


if __name__ == "__main__":
    main()
