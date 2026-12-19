# Arsenal title odds: what the recent draws cost

[![tests](https://github.com/je-star14/arsenal-title-odds/actions/workflows/tests.yml/badge.svg)](https://github.com/je-star14/arsenal-title-odds/actions/workflows/tests.yml)

**Question:** Arsenal drew four league games in a row in November and December 2026 (Newcastle 2-2, Man City 2-2, Brentford 1-1, Tottenham 1-1), then beat Bournemouth 4-1. How much did those draws cost them in the 2026-27 Premier League title race?

## Answer

After beating Bournemouth, Arsenal are **82.2%** to win the league (results to 14 Dec 2026). Had the four draws been wins, they would be **97.7%**. On its own, the Man City draw cost the most of any single game, because it was a six-pointer: a win would have given Arsenal two more points and taken one off their nearest challenger. Every other result, the Bournemouth win and City's own results included, is kept as it really was.

| Scenario (Arsenal title chance, 50,000 simulated seasons) | Arsenal | Man City | Points (Arsenal v City) |
|---|---|---|---|
| Before the Newcastle game (21 Nov) | 78.8% | 14.8% | 27 v 21 |
| Actual, now (after Bournemouth) | 82.2% | 12.2% | 34 v 28 |
| If Arsenal had won all four | 97.7% | 1.7% | 42 v 27 |
| Won only Newcastle | 88.0% | 8.5% | 36 v 28 |
| Won only Man City | 89.6% | 6.8% | 36 v 27 |
| Won only Brentford | 88.2% | 8.5% | 36 v 28 |
| Won only Tottenham | 88.0% | 8.5% | 36 v 28 |

Full output: [`outputs/title_scenarios.csv`](outputs/title_scenarios.csv).

Arsenal's chance is higher now than before the Newcastle game (78.8%) because they beat Bournemouth while City drew 3-3 with Chelsea, so the gap is back to six points. The single-game gains (+5.8 to +7.4 percentage points each) add up to more than the all-four gain (+15.5), because a title chance flattens as it nears 100%: each extra win buys less.

**Adding the wins back one at a time, in date order** (each step keeps the earlier wins; every other result, City's included, stays as it really was):

| Step | Arsenal points | Arsenal | Man City | Gain for Arsenal |
|---|---|---|---|---|
| Actual, now | 34 | 82.2% | 12.2% | |
| + beat Newcastle | 36 | 88.0% | 8.5% | +5.8 |
| + beat Man City | 38 | 93.3% | 4.6% | +5.3 |
| + beat Brentford | 40 | 95.9% | 2.9% | +2.6 |
| + beat Tottenham | 42 | 97.7% | 1.7% | +1.8 |

Each win adds 2 points (a win's 3 replaces the draw's 1). The City win also takes away the point City got from the draw, so City finish that what-if on 27, not 28. In this order it is not the biggest step, because Arsenal are already near the top by then and each extra win buys less; on its own (table above) it is worth the most.

## Updates

The same code is rerun as new results come in; only the data and the cut-off date change.

| Version | Results up to | Arsenal now | If the four draws had been wins |
|---|---|---|---|
| [`v2026-12-07`](https://github.com/je-star14/arsenal-title-odds/tree/v2026-12-07) | 6 Dec 2026 (after the Tottenham draw) | 73.0% | 95.2% |
| Current | 14 Dec 2026 (after Arsenal 4-1 Bournemouth) | 82.2% | 97.7% |

## Data

- **Results and bookmaker closing odds:** [football-data.co.uk](https://www.football-data.co.uk/) free Premier League CSVs. The model uses the latest three seasons (2024-25 to 2026-27, up to 14 Dec 2026); three seasons validated better than two or four.
- **Expected goals (xG):** Fantasy Premier League (FPL) player xG, added up by team ([`src/fpl_xg.py`](src/fpl_xg.py)). Providers use different xG models, so the project sticks to one. FPL also covers past seasons, which football-data does not. For 2026-27 the two agree almost exactly (correlation 0.997 on 280 team-matches).

## Approach

- **Team ratings:** a time-weighted Poisson goals model (Maher type, with Dixon-Coles time decay). Each team gets an attack and a defence rating, plus one home advantage: log(goal rate) = intercept + home + attack(team) - defence(opponent). Matches are weighted by exp(-0.002 x days ago), a half-life of about a year. A ridge penalty (2.0) keeps the ratings identifiable and pulls teams with little Premier League data (promoted sides) towards average. For 2026-27 the target is a 50/50 blend of goals and xG, which is less noisy than goals alone; earlier seasons use goals.
- **Choosing the settings:** rolling forecasts on the 120 matches from 1 Sep 2026. Before each matchday the model is refitted on earlier matches only, and its home/draw/away probabilities are scored by log loss (lower is better). 30 combinations of decay, xG weight and ridge were tried ([`outputs/validation.csv`](outputs/validation.csv)). Because those matches picked the settings, their score (1.0478) is not a fair measure of accuracy. The fair test is below.
- **Season simulation:** every unplayed fixture (230 at 14 Dec) is simulated 50,000 times with Poisson scorelines and Premier League tie-breaks (points, goal difference, goals scored). Every scenario uses the same random futures (common random numbers), so differences between scenarios come only from the past results, not from simulation noise.
- **What-ifs:** each draw is replaced by a one-goal Arsenal win, keeping today's ratings fixed, so the comparison measures the value of the points alone. "Before Newcastle" refits the ratings on matches before 21 Nov.

## Fair test: original v tuned v Dixon-Coles

[`src/dixon_coles.py`](src/dixon_coles.py), results in [`outputs/dixon_coles_test.csv`](outputs/dixon_coles_test.csv). Decay and ridge were tuned on 2024-25 only, then every version was scored on the 350 matches of 2025-26 from 1 September. No version had its settings picked on those matches, and every forecast uses only earlier matches. Goals only; the xG weight is tested separately below.

| Model | Settings | Log loss, 2025-26 |
|---|---|---|
| Poisson (used here) | original: decay 0.002, ridge 2 | 1.0276 |
| Poisson | tuned: decay 0.004, ridge 1 | 1.0276 |
| Dixon-Coles | original | 1.0253 |
| Dixon-Coles | tuned: decay 0.004, ridge 1 | 1.0256 |
| Bookmaker closing odds | - | **1.0136** |

- **Tuning did not help**, so the original settings stay.
- **Dixon-Coles** adds one number that corrects the chances of 0-0, 1-0, 0-1 and 1-1. It was slightly better, but the gap (0.0022, standard error 0.0021) could be luck. It barely changes the answer: Arsenal 82.0% now and 97.9% with four wins, against 82.2% and 97.7% ([`outputs/title_scenarios_dixon_coles.csv`](outputs/title_scenarios_dixon_coles.csv)).
- **A second tuning run** ([`src/tune.py`](src/tune.py)) used 2024-25 and 2025-26 for decay and ridge, and early 2026-27 for the xG weight. It chose decay 0.004, xG weight 1 and ridge 2, which gives 79.1% now and 97.0% with four wins ([`outputs/title_scenarios_tuned.csv`](outputs/title_scenarios_tuned.csv)). So the settings move the headline by a few points, and the story stays the same.

## Fair test: how much should xG count?

[`src/xg_test.py`](src/xg_test.py), results in [`outputs/xg_weight_test.csv`](outputs/xg_weight_test.csv). FPL xG for every season. It starts in gameweek 16 of 2022-23; earlier matches use goals.

The published recipe (xG for the season being forecast, goals before that; decay 0.002, ridge 2) on the same 350 matches of 2025-26:

| xG weight | Log loss, 2025-26 |
|---|---|
| 0 (goals only) | 1.0276 |
| 0.25 | 1.0261 |
| **0.5 (published)** | **1.0258** |
| 0.75 | 1.0264 |
| 1 (xG only) | 1.0281 |
| Tuned on 2024-25: decay 0.012, xG weight 1, ridge 0.5 | 1.0377 |
| Bookmaker closing odds | 1.0136 |

- **The 50/50 mix stays.** It scored best here, but the gaps between weights are small enough to be luck, and 2024-25 preferred xG only. The test supports using a mix; it does not prove that 50% is the exact right number.
- **Tuning on one season did not carry over.** The tuned settings were much better on 2024-25 (0.9658 against 0.9881) and worse on 2025-26. The first search stopped at the edge of its range, so it was widened and rerun; both versions lost to the published settings.
- **Using xG for every past season** did not help either (1.0275 at 50/50). It would give 81.2% now and 97.6% with four wins ([`outputs/title_scenarios_xg_all.csv`](outputs/title_scenarios_xg_all.csv)).

## Fresh test: the frozen model on unseen seasons

[`src/unseen_check.py`](src/unseen_check.py), results in [`outputs/unseen_season_check.csv`](outputs/unseen_season_check.csv). 2025-26 had been used for several comparisons above, so the model was frozen as published (decay 0.002, ridge 2, 50/50 FPL xG for the season being forecast) and scored once on two seasons that no setting was picked or scored on. The rule was written in the script before it ran. Same rolling forecasts from 1 September, three-season window (so 2020-21 and 2021-22 feed the ratings). "Typical chance" is exp(-log loss): the chance the forecast typically gave the actual result. Guessing a third each scores 1.0986 (33.3%).

| Season | Matches | Model log loss | Bookmakers | Typical chance, model v bookmakers |
|---|---|---|---|---|
| **2023-24 (FPL xG for every match)** | 351 | **0.9360** | 0.9062 | 39.2% v 40.4% |
| 2022-23 (FPL xG from gameweek 16 only) | 331 | 0.9912 | 0.9597 | 37.1% v 38.3% |
| 2025-26 (used for the tests above) | 350 | 1.0258 | 1.0136 | 35.8% v 36.3% |

- **It holds up against guessing** in every season. The raw scores differ mostly because some seasons are easier to predict: the bookmakers' scores move the same way.
- **The fair comparison is the gap to the bookmakers.** It was about 1.2 points on both unseen seasons (0.030 and 0.031 in log loss, more than three standard errors each), against 0.4 on 2025-26. So 2025-26 made the model look closer to the market than it usually is. Across all three seasons it is about a point behind.
- **xG helped on 2023-24** (0.9360 against 0.9400 with goals only), in line with 2025-26. 2022-23 has xG for only part of the season and barely moved (0.9912 against 0.9920).
- **Dixon-Coles added nothing** on these seasons (0.9355 and 0.9924), so the plain model stays.

## Checks and limitations

- **Ratings held fixed:** a run of draws may also say something about how good Arsenal are right now. Letting the ratings react (refitting them on the what-if results) moves the three-game case (Newcastle, Man City, Tottenham) from 95.8% to 96.5%, so this choice moves the headline by less than a point.
- **xG source:** using football-data's own xG for 2026-27 instead gives 81.6% now and 97.6% with four wins ([`outputs/title_scenarios_football_data_xg.csv`](outputs/title_scenarios_football_data_xg.csv)).
- **Versus the betting market:** the bookmakers were better on 2025-26 (1.0136 against 1.0258) and on both unseen seasons (about 1.2 points of typical chance). The model does not beat the market.
- **Before v now** mixes several effects (five Arsenal results, City's results and three weeks of updated ratings). Only the what-if comparisons isolate the points.
- **Probably a bit overconfident:** the model knows goals and chance quality, not injuries, transfers or fixture congestion, and it assumes every team stays as good as it is today for the rest of the season.

## Extra free data

[`src/extras.py`](src/extras.py), results in [`outputs/extra_data_tests.csv`](outputs/extra_data_tests.csv). Any new weight was chosen on 2025-26 and scored once on 2026-27. The base model's own settings were picked on those 2026-27 matches, so every score in this table is slightly flattering; read the gaps, not the levels, and treat them as provisional.

| Added | Test log loss | vs base |
|---|---|---|
| Base model | 1.0478 | - |
| Elo (ClubElo method, rebuilt from results) blended in | 1.0482 | no gain |
| Transfermarkt squad value as the rating prior | 1.0535 | worse |
| Market-odds ratings as the rating prior | 1.0479 | no gain |
| FPL starting XI strength against the usual XI | 1.0387 | better |

Line-ups are only known about an hour before kick-off, so they sharpen next-match forecasts but cannot change the season simulation. `extras.py` also needs Transfermarkt and FPL files in `data/raw/tm/` and `data/raw/fpl/`, which are not downloaded automatically.

## How to run

```
pip install -r requirements-lock.txt   # exact versions (requirements.txt lists the minimums)
python src/fetch_data.py      # football-data.co.uk CSVs into data/raw/
python src/fpl_xg.py          # FPL xG for every season into data/raw/fpl_xg.csv
python src/validate.py        # settings grid, writes outputs/validation.csv
python src/scenarios.py       # title chances, writes outputs/title_scenarios.csv
python src/dixon_coles.py     # fair test (about 20 minutes), writes outputs/dixon_coles_test.csv
python src/tune.py            # second tuning run, writes outputs/tuning.csv
python src/scenarios.py --tuned         # title chances with the tuned settings
python src/scenarios.py --dixon-coles   # title chances with the low-score correction
python src/league_table.py    # title chances for all 20 teams
python src/xg_test.py         # xG weight test (about 15 minutes), writes outputs/xg_weight_test.csv
python src/scenarios.py --xg-all             # FPL xG for all three seasons
python src/scenarios.py --football-data-xg   # football-data's own xG
python src/unseen_check.py    # frozen model on 2022-23 and 2023-24 (about 10 minutes)
pytest -q tests               # model, simulator and config checks
```

**Settings** live in `config.toml`: the forecast date and current season, the published and tuned model settings (decay, xG weight, ridge), the number of simulated seasons and the seed, and the data and output folders. `src/config.py` reads it and every script takes its settings from there, so the published settings are written once rather than in six scripts. The search grids in `validate.py`, `tune.py` and `xg_test.py` stay in those scripts, because they define each experiment. `tests/test_config.py` checks the file loads and its values make sense.

The 2026-27 file updates about twice a week. The results above use the file as of 16 Dec 2026 (matches to 14 Dec); a fresh download includes later matches, so the numbers will move.

Data: football-data.co.uk; Fantasy Premier League, with past seasons from the [vaastav archive](https://github.com/vaastav/Fantasy-Premier-League). Licence: MIT.
