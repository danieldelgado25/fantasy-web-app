# Roadmap & Deferred Feature Notes

Design notes for decisions made and features intentionally deferred, so context isn't lost between sessions. Update this file when a deferred item is picked back up or a decision below changes.

## Phases to deployment

Check items off as they land. The site is mainly for recruiters and interviewers, so launch doesn't wait on Phase 5: the public project log and accuracy section show how the model is being evaluated while it runs.

### Phase 1: Deployment readiness (done)
- [x] Fix the API start command, stale seasons and projection errors
- [x] Use rosters and each team's next unplayed game
- [x] Pin dependencies and stop mock data reaching production

### Phase 2: Prediction pipeline (done)
- [x] Official PPR points, and shared stat groups for future positions
- [x] One model per stat, with a corrected last-3-games baseline
- [x] Prediction log, scoring, the passing bar and a season replay
- [x] Top 20 table and a static projections file

### Phase 3: Start live logging (deadline: before the Nov 5 kickoff)
- [x] Push `deploy-readiness`
- [x] Merge it to `main`
- [x] Run the daily job for the first time (the Nov 3 scheduled run never fired, so it was started by hand)
- [x] Confirm its commit updated `backend/predictions/2026.csv` and `projections.json`
- [x] Confirm the next scheduled daily run works (runs land daily, but GitHub often starts them hours late)

Done when: week 9 predictions are on GitHub before kickoff and the daily job runs unattended.

### Phase 4: CI
- [x] Run backend tests, lint, the frontend type check and the build on every push
- [x] Push a deliberately failing branch to prove CI catches it
- [x] Decide how to enforce CI: not yet, revisited in Phase 6
- [x] Write down what to do when CI or the daily job fails (see "When something fails")

Done when: every push is checked and failures are visible. For now, merge only after a green check.

### Phase 5: Prove the model (weeks 9-12 live, first verdict after Nov 30)
- [x] Add a weekly predicted-vs-actual table for targets, catches and points (`backend/predictions/<season>_review.csv`)
- [ ] Review each finished week using that table
- [x] Replace the fixed 0.30 ranking bar with beating the baseline's ranking
- [x] Add next-game context back, with training and serving using the same game
- [x] Test past-error features and other model types: nothing beat the current model, so it stays unchanged for the live weeks
- [x] Pass the bar on four finished live weeks: 20 of 20 predictions, and better than the baseline on both MAE and ranking. Passed on weeks 11-14: MAE 6.97 vs 7.84, ranking 0.31 vs 0.14

Done when: `backend/predictions/2026_report.json` shows the live gate passed. A model change restarts the four-week window, so week 15 is the last week a new window can start this season.

Findings so far, walking forward through 2023-2025 (54 weeks) for each week's top 20:

| Ranking method | 2023-2025 | 2026 so far |
|---|---|---|
| Last 3 games average (baseline) | 0.162 | 0.186 |
| Season points per game | 0.205 | 0.188 |
| Current model | 0.241 | 0.268 |
| Current model + next game's context | 0.258 | 0.297 |

- A fixed 0.30 bar was miscalibrated: the model's 4-week average ranged from 0.05 to 0.37 and reached 0.30 in only 24% of windows, so passing would be largely luck. It beat the baseline's ranking in 80% of windows, and 87% with next-game context.
- Next-game context (home or away, dome, game total, implied team total) was the only input that helped in both periods, by about 0.02-0.03, which isn't conclusive on its own. It's now in the model.
- Season form and opponent defense added almost nothing, and gradient boosting did no better than Ridge.
- With next-game context, the replay of weeks 4-7 passes: ranking 0.24 vs a baseline of 0.15, MAE 6.92 vs 8.43. Live weeks are what count.
- Past-error features didn't help. Using errors from predictions made before each game, and training on identical rows, ranking changed by -0.007 to +0.003 (within noise) and points MAE got worse by 0.035-0.045 over 2023-2025. Targets and catches were effectively unchanged, and 2026 showed the same pattern. Weekly retraining already learns from each result. Revisit with more data, or if the live review shows a player's misses persisting.
- Scaling the inputs didn't help (2026-11-03). StandardScaler with alpha 1, alpha tuned by leave-one-season-out CV (316 every season) or RidgeCV each week all stayed within noise of the unscaled model: at best ranking +0.005 +/- 0.006 and MAE -0.010 +/- 0.009 over 2023-2025, then -0.004 and +0.010 on 2026. Script: `backend/experiments/scaling_compare.py`.
- Stronger regularization, ElasticNet, random forest, boosted trees and a Ridge-plus-boosted blend all stayed within noise of Ridge (over 2023-2025, ranking at most +0.008 and MAE at most 0.015 better). Random forest was slightly ahead in both 2023-2025 and 2026, but by much less than the noise, so it isn't worth the added complexity yet.
- The model ranks volume better than scoring: in the replay of weeks 2-7, catches 0.38, targets 0.34, points 0.32, yards 0.26, touchdowns 0.18. Better opportunity data was the next thing to test.
- Touchdowns drive the biggest misses. In that replay, a player's points miss averaged -3.1 with no touchdown, +6.9 with one and +15.7 with two, while weekly target and catch totals stayed close to actual.
- Opportunity data from nflverse didn't clear the noise. On identical rows (2023-2025 ranking change, then 2026): expected production +0.010 and +0.014; teammates ruled out +0.010 and +0.001; red-zone, end-zone and deep targets +0.008 and +0.004; snap share +0.006 and -0.034. Ball quality, separation, drops and broken tackles, unused box-score columns, team pass volume and own injury status showed nothing reliable either. Using every group together made 2026 points error worse.
- Keep under consideration: expected production (`load_ff_opportunity`), the only group ahead on ranking in all four seasons, and teammates ruled out (`load_injuries`), the strongest 2023-2025 result. Tested together, they stayed within noise: ranking +0.012 over 2023-2025 and +0.009 in 2026, with points MAE 0.011 better and then 0.024 worse. Revisit if the live verdict fails. Scripts: `backend/experiments/opportunity_build.py` and `opportunity_compare.py`. Route participation can't be used because `load_participation` stops at 2025.
- Touchdown-specific models didn't hold up. Poisson regression, 16-game history, expected touchdowns and red-zone targets raised touchdown ranking by up to +0.035 over 2023-2025, but the best combinations did worse on 2026 (-0.027 to -0.076). Points ranking moved at most +0.009 and then -0.008, so none were added. Script: `backend/experiments/touchdown_compare.py`, which reads the file `opportunity_build.py` writes.

### Phase 6: Deployment preparation
- [ ] Decide whether to enforce CI. GitHub's required checks would also reject the daily job's direct commits to `main`, so it would need a bypass or a separate data branch
- [x] Connect the GitHub repo in Vercel with root directory `frontend`, and set the production branch to something other than `main` so pushes stay previews until launch
- [x] Fix the critical TanStack Start flaw Vercel blocked, scan git history for secrets and update flagged build tools
- [x] Add a public project log of adjustments and re-evaluations
- [ ] Add a project log entry whenever the model, its evaluation or the site changes in a way worth explaining
- [x] Confirm the daily job's commit triggers a Vercel rebuild
- [x] Test the preview on desktop and phone
- [x] Add a short note to the site saying what the numbers are and when they were updated
- [x] Show accuracy on the site, with live results and replays kept separate
- [x] Remove the deprecated files flagged for manual removal

Done when: a preview URL shows current data without any manual steps.

### Phase 7: Public launch
- [x] Make a first production deployment, by updating the `production` branch to `main`
- [x] Point Vercel's production branch back to `main`, so each daily job commit publishes fresh data automatically, then flag the `production` branch for removal
- [x] Confirm the production URL opens without a login: https://wr-projections.vercel.app
- [ ] Share the link and confirm it works without cloning anything
- [x] Watch the first week of unattended refreshes (Nov 6-12: one data commit each day)

Done when: anyone can open the link and see this week's projections.

### After launch
Roster-based pivots and the player news monitor, described below. Next steps from the 2026 season review, including more positions, are in the next section.

### Next steps from the 2026 season review (2026-12-21)
Scored from the full prediction log, weeks 9-15 live (885 scored WR games): MAE 4.83 vs 5.08 for the baseline, R² 0.34 vs 0.21, better in 6 of 7 weeks. The edge over the baseline (about 5%) hasn't grown since September. In order:
- [x] Zero projections for WRs listed Out for the projected game. Before this, 16 of 168 top-24 projections in weeks 9-15 went to WRs with no stat line, and 10 of them were listed Out. Applied to the logged weeks, it would have cut those 16 to 6, with no wrongly zeroed player
- [ ] Decide how to handle Questionable WRs, 4 of the remaining 6: keep the projection and flag it, or discount it. Test against the log before changing anything
  - Tested on the log (2026-12-21), counting a missed game as 0 points, weeks 9-15 live then 2-8 replay. Script kept outside the repo; statuses from `injury_report_statuses`:

    | Status for the projected game | Projections | Played | Points if played vs projected |
    |---|---|---|---|
    | Questionable | 48, 56 | 79%, 66% | 9.4 vs 9.5, 9.5 vs 8.9 |
    | Did not practice, no game status | 13, 13 | 38%, 46% | 7.3 vs 9.7, 10.5 vs 9.0 |
    | Doubtful | 2, 3 | 0 of 5 | none played |

  - Questionable: when they play, the projection is about right, so the miss is only whether they play. Scaling by 0.7-0.8 lowered MAE on these rows by about 0.45 in both periods (5.82 to 5.36 live, 5.45 to 5.02 replay), but that turns a "points if active" number into an expected value, which reads oddly next to everyone else's. Leaning: keep the projection, keep the flag
  - Doubtful: none of 5 played. Zeroing Doubtful like Out looks right, but 5 is too few to be sure and Doubtful was left out of the Out change on purpose. Needs a decision
  - Did not practice: too few rows (26) to act on. Flag only
  - Timing: the refresh runs at 08:17 and 14:17 UTC, so the runs on the morning of each game day come after the final report (Friday for Sunday games). Game-day changes such as inactives, about 90 minutes before kickoff, are missed. Not yet checked: how soon nflverse publishes the final report
- [x] Score and publish the full log, not only the top 20 by season points (about 1 in 8 logged projections). Keep the top-20 gate as is; this adds a wider view next to it. `score_full_log` in `predictions.py`, shown as one line under each accuracy table. Weeks 9-14 live: MAE 4.77 vs 5.02, ahead in 5 of 6 weeks
- [ ] Benchmark against a free consensus projection, saved before kickoff like this model's own. The source must allow automated use (Sleeper's terms don't). This decides whether the public site is worth growing; if it loses, the site's value is its open, frozen, self-scored log
  - First result (2026-12-21, script kept outside the repo): ranking only, against FantasyPros' weekly PPR WR consensus (ECR) from nflverse's archive (`load_ff_rankings("all")`, scraped each Friday). Each week used the last scrape before that Sunday and only players whose game came after it, so neither side saw the result. Pool: the consensus top 48 who played

    | Weeks | Ranking: model | Ranking: last 3 | Ranking: consensus | Top-24 hits: model / consensus | Weeks model ranked better |
    |---|---|---|---|---|---|
    | 9-14 live | 0.37 | 0.28 | 0.48 | 15.3 / 16.2 | 0 of 6 |
    | 2-8 replay | 0.35 | 0.27 | 0.41 | 15.4 / 15.6 | 1 of 7 |

  - Consensus ranks better in every live week. The model covers about half the distance from the last-3 average to consensus. Picking the pool by the model's top 48 instead gave the same answer (live 0.40 vs 0.49)
  - Not done yet: points accuracy. The archive keeps only ranks; FantasyPros' points projection (`r2p_pts`) is in `load_ff_rankings("week")`, which holds the current week only. Comparing points means saving that file each week before kickoff, like the prediction log
  - Not checked: whether FantasyPros or DynastyProcess terms allow showing their numbers on the public site. Keep the comparison internal until that's known
  - Re-ran the opportunity experiments (Phase 5) on 2026 weeks 1-14, since the gap to consensus is the condition set for revisiting them. Ranking change vs the current model, 2023-2025 then 2026, +/- standard error:
    - Expected production (`load_ff_opportunity`): +0.009 +/- 0.007, then +0.016 +/- 0.008. Ahead in all four seasons, the only group that is. Points MAE unchanged, targets ranking about 0.01 worse
    - Teammates ruled out: +0.009 +/- 0.005, then -0.001 +/- 0.006. No longer a candidate
    - Every other group stayed within noise or got worse in 2026
  - So expected production is worth a proper test as a model change, but at about +0.01-0.02 it closes a small part of the 0.10 gap to consensus. A model change restarts the four-week gate window (Phase 5)
  - The build needed a workaround: nflverse's 2026 FTN charting file has a UTC datetime the other seasons lack, so `load_ftn_charting` over several seasons fails. Loading one season at a time and dropping the time zone fixes it; `opportunity_build.py` itself is unchanged
- [x] Check calibration at the extremes: 20+ point games averaged a 13.0 projection, and the 3-6 point range ran about 0.5 high. Test a fix on 2023-2025 first, since big games are mostly touchdown luck (see Phase 5)
  - Tested 2026-12-21 (script kept outside the repo): train on seasons before S, project S, for 2023-2026. Each fix was fit only on the previous season's held-out projections
  - The model is already calibrated. Fitting actual points to projected points on the previous season gave slopes of 0.93-1.02 and intercepts near 0, so there is nothing to correct
  - The 20+ figure was grouped by the result: grouping by actual points makes the top look under-projected for any calibrated model, because big games are mostly unforeseeable. Held-out 20+ games were projected 12.2-13.0 every season. Grouped by projection, the live log is within about 0.5 points in every range with 90+ games (3-6 projected ran 0.5 high)
  - No fix held up. A linear refit or isotonic regression moved MAE by -0.03 to +0.06 with no consistent direction. Stretching projections 25% away from the mean raised RMSE every season (+0.06 to +0.11). Top-24 hits and ranking were unchanged or within noise. Nothing changes
- [ ] Add TE, then RB, on the same pipeline. `stats.py` already combines stat groups by position; each needs its own baseline and gate

Not a next step: teammate-absence features. The review suggested them, but they were already tested and stayed within noise (Phase 5 findings). Revisit only if the consensus benchmark shows a gap they could close.

### Player prediction tracker
- [x] Publish each player's weekly projected vs actual points (`frontend/public/data/player_history.json`, written by `evaluate.py`). Live predictions win over a replay of the same week; replay weeks (2-8 in 2026) are flagged
- [x] Show it under the selected player's projection, collapsed by default, with a Replay tag
- [ ] Widen it from players in `projections.json` to every logged player. Kept small for now (about 85 KB vs an estimated 200 KB)
- [x] Add a reliability grade per player (dud and boom rates, e.g. "B (7 of 9 games at 10+)"), with cutoffs set from 2023-2025
  - Tiers by PPR: Dud under 5, Low 5-10, Solid 10-15, Strong 15-20, Boom 20-30, NUCLEAR 30+
  - Grade is the share of games at 10+: A 83%+, B 69%+, C 59%+, D 50%+, else F (2023-2025 percentiles of each season's top 36 WRs by points per game, 8+ games)
  - Only this season's top 36 are graded; others show "Off the radar", and under 4 games gets no grade

Done when: picking any player shows their weekly history, and the daily job updates it on its own.

## When something fails

- **CI fails:** open the run from the commit's red X. For the backend, run `python -m pytest` from `backend/`. For the frontend, run `bun run lint`, `bunx tsc --noEmit` and `bun run build` from `frontend/`. Fix it on the branch and don't merge until it's green.
- **The daily job fails:** the site keeps its last good data, so nothing is urgent. Read the failed step in the Actions tab. Late or unavailable nflverse data usually clears by itself, so rerun it by hand or wait for the next day's run.
- **"No projectable players":** expected between seasons, when there are no upcoming games. Otherwise, check whether roster or schedule data changed.
- **The daily job stops running:** GitHub can pause scheduled workflows after 60 days without repo activity. Re-enable it from the Actions tab each September.
- **Bad data got published:** revert the job's commit. Don't edit the log by hand, because its git history is what proves predictions came before kickoff.

## Deployment architecture

- **Frontend (React):** deploy to Vercel. Zero-config GitHub deploys, preview URLs per PR — a strong fit for a static/SSR React app.
- **No always-on backend:** a scheduled GitHub Action runs `train.py` and `evaluate.py`, then commits `frontend/public/data/projections.json` and the prediction log. That push rebuilds the site. It's free on a public repo, nothing sleeps, and git history proves when each prediction was made. Reasoning over a hosted API: projections are precomputed anyway, so a server would only add cold starts and another host to maintain. The old Flask API was removed on 2026-11-03; if a feature ever needs per-request logic, it's in the git history before that date.

## Passing bar for the model

Scored in `backend/wr_predictor/predictions.py`, over the latest 4 finished weeks for the top 20 players as ranked before each game: all 20 predictions made, and better than the last-3-games baseline on both MAE and rank correlation. Prediction tracking takes priority over deploying.

Past-error features ("how far off was last week") are not in the model yet. Add them only if a backtest shows they beat the model without them, since one week's miss is often just touchdown luck.

## Deferred: rest-of-season (ROS) rankings

Not scheduled — needs a decision on approach before work starts. The current model only predicts one week ahead (`next_week_ppr_points`), so ROS isn't a free extension of it. Options, in increasing rigor:

1. **Chain the weekly model forward** — predict week N, feed that prediction into the rolling-average features, predict week N+1, repeat. Cheapest to build; error compounds each step out.
2. **New target variable** — e.g. `rest_of_season_avg_ppr`, trained directly rather than chained. More accurate, but is real modeling work: a new label in `targets.py` plus its own train/eval.
3. **Heuristic estimate** — project current usage metrics (target share, air yards) forward as a steady state, adjusted for schedule/byes. Fastest v1, least statistically rigorous.

Revisit once there's a clearer view on which trade-off is acceptable.

## Future feature: roster-based pivots

Rosters add a layer of organization beyond position rankings: when a top player is hurt, show who else on that team to pivot to. `filter_to_active_roster` already loads the weekly roster data this would build on. Not scheduled.

## Future feature: player news monitor

Not buildable yet — noted here so the design isn't lost before it's picked up.

**Goal:** when news breaks about a player (injury, role change, etc.), reflect its projected impact on that player's rankings — eventually automatically.

**Sketch:**
- **Ingestion:** a scheduled job polling news/injury sources (beat reporters, official injury reports, RSS/API feeds).
- **Impact scoring:** feed each item to an LLM with a structured prompt asking for a classification (severity, direction, confidence) rather than free text.
- **Applying it to projections — key design decision:** do *not* fold news sentiment into the trained model's features. The model's value is being a reproducible, leakage-free, stat-based forecast (see main [README.md](README.md)); mixing in sparse, hard-to-backtest LLM judgments would compromise that and make the model much harder to evaluate. Instead, apply news-driven adjustments as a **separate, clearly-labeled overlay** on top of the base projection (e.g. "base: 14.2 pts — flagged: questionable, hamstring, reported 9/2") rather than blending it into one number. Keeps the base model's integrity intact and the adjustment explainable.

This is its own project phase (ingestion + LLM classification + adjustment layer + UI surfacing), to be designed properly once the web app MVP and weekly rankings exist.

**Where it stands (2026-11-05):** the Injuries tab is a first step. It lists every WR on nflverse's official injury report or a reserve list, refreshed by the twice-daily job, and records when each status was first seen, since nflverse has no time stamps. Two limits remain:
- **Not real time:** news appears only after the next run, up to about 18 hours later. Real time needs a source that publishes as news breaks, checked every 15-30 minutes by a frequent schedule or an always-on service. Check the source's terms of use first: Sleeper was ruled out because its terms bar third-party automated access.
- **Reserve lists aren't named:** nflverse rosters mark a reserve list (`RES`) without saying whether it is IR, PUP or another list, so the tab shows all of them as IR with a note. A source that names the list would fix this.
