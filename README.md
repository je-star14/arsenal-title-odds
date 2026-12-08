# Arsenal title odds: what the recent draws cost

[![tests](https://github.com/je-star14/arsenal-title-odds/actions/workflows/tests.yml/badge.svg)](https://github.com/je-star14/arsenal-title-odds/actions/workflows/tests.yml)

**Question:** Arsenal drew four league games in a row in November and December 2026 (Newcastle 2-2, Man City 2-2, Brentford 1-1, Tottenham 1-1). How much did those draws cost them in the 2026-27 Premier League title race?

## Answer

The four draws cut Arsenal's title chance from **95.1%** (if all four had been wins) to **72.2%** (actual, 7 Dec 2026). The Man City draw cost the most of any single game, because it was a six-pointer: a win would have given Arsenal two more points and taken one off their nearest challenger.

| Scenario (Arsenal title chance, 50,000 simulated seasons) | Arsenal | Man City | Points (Arsenal v City) |
|---|---|---|---|
| Before the Newcastle game (21 Nov) | 78.5% | 15.4% | 27 v 21 |
| Actual, after four draws | 72.2% | 20.8% | 31 v 27 |
| If Arsenal had won all four | 95.1% | 3.8% | 39 v 26 |
| Won only Newcastle | 79.8% | 15.5% | 33 v 27 |
| Won only Man City | 82.2% | 12.8% | 33 v 26 |
| Won only Brentford | 79.9% | 15.5% | 33 v 27 |
| Won only Tottenham | 79.8% | 15.5% | 33 v 27 |

Full output: [`outputs/title_scenarios.csv`](outputs/title_scenarios.csv).

The single-game gains (+7.6 to +10.0 percentage points each) add up to more than the all-four gain (+22.9), because a title chance flattens as it nears 100%: each extra win buys less.

## Data

[football-data.co.uk](https://www.football-data.co.uk/) free Premier League CSVs: results, expected goals (xG) and bookmaker closing odds. The model uses the latest three seasons (2024-25 to 2026-27, up to 7 Dec 2026); three seasons validated better than two or four.

## Approach

- **Team ratings:** a time-weighted Poisson goals model (Maher type, with Dixon-Coles time decay). Each team gets an attack and a defence rating, plus one home advantage: log(goal rate) = intercept + home + attack(team) - defence(opponent). Matches are weighted by exp(-0.002 x days ago), a half-life of about a year. A ridge penalty (2.0) keeps the ratings identifiable and pulls teams with little Premier League data (promoted sides) towards average. For 2026-27 the target is a 50/50 blend of goals and xG, which is less noisy than goals alone; earlier seasons use goals.
- **Choosing the settings:** rolling-origin validation on the 120 matches from 1 Sep 2026. Before each matchday the model is refitted on earlier matches only, and its home/draw/away probabilities are scored by log loss. 30 combinations of decay, xG weight and ridge were tried ([`outputs/validation.csv`](outputs/validation.csv)). The chosen model scored 1.0476, against 1.0537 for bookmaker closing odds and 1.0849 for a no-skill base rate.
- **Season simulation:** every unplayed fixture (240 at 7 Dec) is simulated 50,000 times with Poisson scorelines and Premier League tie-breaks (points, goal difference, goals scored). Every scenario uses the same random futures (common random numbers), so differences between scenarios come only from the past results, not from simulation noise.
- **What-ifs:** each draw is replaced by a one-goal Arsenal win, keeping today's ratings fixed, so the comparison measures the value of the points alone. "Before Newcastle" refits the ratings on matches before 21 Nov.

## Checks and limitations

- **Ratings held fixed:** a run of draws may also say something about how good Arsenal are right now. Letting the ratings react (refitting them on the what-if results) moves the three-game case (Newcastle, Man City, Tottenham) from 92.0% to 93.1%, so this choice moves the headline by about a point.
- **Versus the betting market:** the settings were chosen on the same 2026-27 matches they are scored on, so the edge over the bookmakers is optimistic. On 2025-26 (350 matches) the bookmakers were better (1.0136 against 1.0276). "Roughly level with the market" is the fair summary.
- **Before v now** mixes two effects (four results and four weeks of updated ratings). Only the what-if comparisons isolate the points.
- The model knows goals and chance quality, not injuries, transfers or fixture congestion.

## Extra free data

[`src/extras.py`](src/extras.py), results in [`outputs/extra_data_tests.csv`](outputs/extra_data_tests.csv). Any new weight was chosen on 2025-26 and scored once on 2026-27.

| Added | Test log loss | vs base |
|---|---|---|
| Base model | 1.0476 | - |
| Elo (ClubElo method, rebuilt from results) blended in | 1.0479 | no gain |
| Transfermarkt squad value as the rating prior | 1.0533 | worse |
| Market-odds ratings as the rating prior | 1.0476 | no gain |
| FPL starting XI strength against the usual XI | 1.0385 | better |

Line-ups are only known about an hour before kick-off, so they sharpen next-match forecasts but cannot change the season simulation. `extras.py` also needs Transfermarkt and FPL files in `data/raw/tm/` and `data/raw/fpl/`, which are not downloaded automatically.

## How to run

```
pip install -r requirements.txt
python src/fetch_data.py      # football-data.co.uk CSVs into data/raw/
python src/validate.py        # settings grid, writes outputs/validation.csv
python src/scenarios.py       # title chances, writes outputs/title_scenarios.csv
pytest -q tests               # model and simulator checks on synthetic data
```

The 2026-27 file updates about twice a week. The results above use the file as of 7 Dec 2026; a fresh download includes later matches, so the numbers will move.

Data: football-data.co.uk. Licence: MIT.
