# NFL Wide Receiver Fantasy Projections

**Live site: https://wr-projections.vercel.app**

A machine learning pipeline and website that project each NFL wide receiver's fantasy production for their next game, using only information available before kickoff. Predictions are saved publicly before each game and scored against what actually happened.

Fantasy football is noisy, so the goal isn't a perfect forecast. It's a reproducible model with an honest answer to one question: does it beat a simple alternative?

## Results so far

**Headline: 14% lower average miss than the baseline (7.13 vs 8.27 points)** on live predictions saved before kickoff, covering 2026 weeks 9-16 and each week's top 20 receivers by season points:

| Measure | Model | Last-3-games average |
|---|---|---|
| **Live, weeks 9-16:** average points miss (MAE, lower is better) | 7.13 | 8.27 |
| **Live, weeks 9-16:** ranking of players (Spearman rank correlation, averaged by week, higher is better) | 0.29 | 0.09 |
| Replay, weeks 2-8: average points miss | 7.09 | 8.45 |
| Replay, weeks 2-8: ranking of players | 0.29 | 0.18 |

- **Week by week:** the model had the lower miss in 7 of the 8 live weeks (all but week 14) and the better ranking in all 8. It has passed its [four-week bar](#how-its-evaluated).
- **Every logged receiver, not only the top 20:** the edge is smaller, about 4% (4.77 vs 4.99 MAE over 1,028 live projections for receivers who played). MAE is lower here because low-usage receivers are easier to predict.
- **Against the experts:** expert consensus rankings still order receivers better than this model does.

Replay weeks were predicted afterwards using only earlier games, so they test the method. Live weeks are the real test: a week's predictions freeze at kickoff, and the git history of [`backend/predictions/`](backend/predictions/) shows when each was made. [`check_freeze.py`](backend/check_freeze.py) enforces this: CI and the refresh job fail if any commit added, edited or removed a prediction for a game that had already started.

These figures are as of December 30, 2026. The site's [Accuracy tab](https://wr-projections.vercel.app/accuracy) updates as each week is scored.

## What exists today

**Scope:** NFL wide receivers only, one game ahead. Tight ends, then running backs, are planned but not built, and there are no rest-of-season projections.

The site has five tabs:

| Tab | What it shows |
|---|---|
| Projections | The top 20 receivers, search across the other active ones, and each player's projected vs actual history |
| Start/Sit | Two receivers compared side by side, with game context |
| Injuries | Receivers on the official injury report or a reserve list |
| Accuracy | Live and replayed results, kept separate |
| Log | What was changed or tested, why, and what happened |

- **Reliability grades:** this season's top 36 receivers are graded A to F on how often they reach 10+ PPR points.
- **Injury handling:** receivers listed Out or Doubtful are projected 0. Questionable receivers keep their projection and are flagged.

## Power BI dashboard

[![Power BI dashboard of model accuracy and receiver reliability](docs/powerbi/dashboard.png)](docs/powerbi/wr_accuracy.pbix)

**Snapshot through week 9 of 2026.** Unlike the site, it does not update on its own. Built in Power BI Desktop from CSVs written by [`export_powerbi.py`](backend/export_powerbi.py). Click the image to download the [`.pbix`](docs/powerbi/wr_accuracy.pbix) (opens in Power BI Desktop).

- **Model error vs baseline by week:** the model's average miss was lower than the last-3-games baseline in every week from 2 to 9, with week 8 close to a tie. Weeks 2-8 are replays; week 9 is the first live week.
- **Biggest average misses:** the largest average misses belong to high-scoring receivers such as CeeDee Lamb and Ja'Marr Chase, whose points swing more from week to week, rather than to low-usage ones.
- **Game tiers for graded WRs:** the 2026 tier spread at that point (Dud 9%, Low 22%, Solid 22%, Strong 19%, Boom 20%, NUCLEAR 8%) matches the 2023-2025 data the tiers were set from, so the cutoffs hold up on new games.
- **Boom vs dud rate:** the grade measures a floor (games at 10+), the scatter shows the ceiling. A receiver can avoid duds and still grade F by living at 5-10 points.

## How it works

```
nflverse data ──> features ──> one Ridge model per stat ──> projections.json ──> website
                                        │
                                        └──> prediction log ──> scored against actual results
```

A GitHub Action is scheduled twice a day during the season (September through February): it pulls fresh data, retrains, updates the projections and scores, and commits the results. That commit is what publishes new numbers to the site, so there's no backend server to host or keep awake.

- **Supervised learning:** Ridge regression, trained on past player-games labeled with what happened in the player's next game.
- **Projected stats:** targets, catches, receiving yards, receiving touchdowns, carries, rushing yards and official PPR points.
- **Inputs:** recent production and usage, target share, air yards, plus the next game's home or away status, dome, game total and implied team total.
- **Players:** the model trains on all receivers. The site highlights the top 20 by points so far, and search reaches the other active receivers.

## How it's evaluated

- **No future information:** every input must be known before kickoff. Past weeks are replayed by removing later games before any features are built, so a replay can't see the games it's predicting.
- **A simple baseline to beat:** each player's average over their last 3 games.
- **A passing bar:** over the latest 4 finished live weeks, all 20 predictions made, and better than the baseline on both MAE and ranking.
- **Weekly review:** predicted vs actual tables for targets, catches and points.

## What testing changed

Most ideas didn't survive testing, and the [project log on the site](frontend/src/lib/projectLog.ts) records them along with the ones that did. A few examples:

- **Removed weather:** game-time weather isn't known before kickoff. Accuracy didn't change, and usable training rows rose from 6,117 to 10,640.
- **Replaced my own target:** a fixed ranking score of 0.30 turned out to be largely luck over 4 weeks, because the score swung from 0.05 to 0.37. The bar now compares against the baseline.
- **Kept the simple model:** boosted trees, random forest, past prediction errors, 10 groups of extra opportunity data and touchdown-specific models didn't reliably beat Ridge regression.
- **Found the limit:** touchdowns drive the biggest misses and remain hard to predict, while target and catch totals stay close on average.

Full findings are in [ROADMAP.md](ROADMAP.md).

## Tech stack

| Area | Tools |
|---|---|
| Data | Python, Polars, [nflreadpy](https://github.com/nflverse/nflreadpy) |
| Modeling | scikit-learn |
| Website | React, TypeScript, TanStack Start, Tailwind CSS |
| Automation and hosting | GitHub Actions, Vercel |

The frontend was scaffolded with Lovable, and the project was developed with help from Claude Code. Learning to work well with AI tools is one of the project's goals.

## Repository layout

```
backend/
  wr_predictor/          pipeline: data loading, features, targets, models, prediction scoring
  train.py               trains the models and writes projections and the prediction log
  evaluate.py            scores predictions and writes accuracy results
  check_freeze.py        fails if a prediction changed after kickoff
  write_injury_news.py   writes the injury feed for the site
  export_powerbi.py      flattens the site's data into CSVs for Power BI
  predictions/           prediction logs, review tables and reports
  experiments/           scripts for model ideas that were tested, kept for reruns
  tests/                 unit tests
frontend/         React site, reading its data from public/data/
docs/powerbi/     Power BI dashboard (.pbix) and its screenshot
notebooks/        data exploration
```

## Run it locally

```bash
# Backend, from backend/
pip install -r requirements-dev.txt
python -m pytest
python train.py
python evaluate.py          # add --replay to regenerate this season's past weeks

# Frontend, from frontend/
bun install
bun run dev
```

## Roadmap

The checklist and open decisions are in [ROADMAP.md](ROADMAP.md). Next up is adding tight ends, then running backs, on the same pipeline. Later ideas include roster-based pivots when a top player is hurt, rest-of-season rankings and a player news overlay.

## Disclaimer

This is an analytics and learning project. Projections are estimates, not guarantees or betting advice.
