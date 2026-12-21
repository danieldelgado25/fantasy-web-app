/** One entry in the public record of how the project has changed and why. */
export interface ProjectLogEntry {
  /** When the change was made, as YYYY-MM-DD. */
  date: string;
  /** What changed or was tested. */
  title: string;
  /** The reason for doing it. */
  why: string;
  /** What was measured or decided as a result. */
  result: string;
}

/** Public source code, so visitors can check the work behind each entry. */
export const REPOSITORY_URL = "https://github.com/danieldelgado25/fantasy-web-app";

/**
 * Newest first. Add an entry whenever the model, its evaluation or the site changes in a
 * way worth explaining, including tests that didn't work out. State which players and
 * seasons each MAE covers, because top-20 and all-WR figures differ a lot.
 */
export const PROJECT_LOG: ProjectLogEntry[] = [
  {
    date: "2026-12-21",
    title: "Projected 0 points for receivers listed Out or Doubtful",
    why: "Injury status was display only, so a receiver ruled out kept a full projection.",
    result:
      "Receivers listed Out or Doubtful for the game are now projected 0 and stay visible with their status. In weeks 9-15, 10 of the 16 top-24 projections that went to receivers who didn't play were for players listed Out; none of the 70 receivers listed Out or Doubtful played. Questionable receivers keep their projection: 66-79% played, and they matched it when they did.",
  },
  {
    date: "2026-11-13",
    title: "Added game tiers and a reliability grade",
    why: "A season average hides how often a receiver actually delivers, and that's what decides whether to start him.",
    result:
      "Each tracked game is tagged Dud (under 5 PPR) through NUCLEAR (30+). This season's top 36 receivers get a grade from their share of games at 10+ points, e.g. B (7 of 9 games), with cutoffs set from 2023-2025. Others show Off the radar, and fewer than 4 games gets no grade.",
  },
  {
    date: "2026-11-13",
    title: "Added each player's prediction history",
    why: "Season-level accuracy covers only the top 20 each week, so there was no way to see how the model has done for one particular receiver.",
    result:
      "Picking a player now shows each finished week's projected and actual PPR points and the difference. Weeks 2-8 are tagged Replay, because they were re-run afterwards using only earlier games; from week 9 on, every row was saved before kickoff. It updates with the daily job.",
  },
  {
    date: "2026-11-10",
    title: "Scored the first live week",
    why: "Week 9 is the first week predicted before kickoff and saved publicly, so it's the first result the model couldn't have been tuned to.",
    result:
      "For the top 20 receivers (18 played), MAE was 7.36 against 8.31 for the last-3-games baseline, and ranking was 0.45 against 0.11. One week isn't a verdict: the passing bar needs four finished live weeks.",
  },
  {
    date: "2026-11-05",
    title: "Added injury status and an Injuries tab",
    why: "A projection is misleading if the player is ruled out, and the official injury report is public before each game.",
    result:
      "Each receiver shows their status from the official weekly report, and the Start/Sit card never recommends a player who is out. Injury status is display only: as a model input, it showed nothing reliable in testing.",
  },
  {
    date: "2026-11-04",
    title: "Added a Start/Sit comparison and split the site into tabs",
    why: "Comparing two receivers is the most common fantasy question, and one long page buried the accuracy results.",
    result:
      "The site now has Projections, Start/Sit, Accuracy and Log tabs. Start/Sit shows each player's projection with game context and how many points the opposing defense allows to receivers. That defense figure is display only, because it didn't help the model.",
  },
  {
    date: "2026-11-03",
    title: "Made the prediction freeze an enforced rule",
    why: "That predictions are saved before kickoff was only checkable by reading git history.",
    result:
      "A check now runs in CI and in the daily job before it pushes. It fails if any commit added, edited or removed a prediction for a game that had already started.",
  },
  {
    date: "2026-11-03",
    title: "Tested scaling the inputs and tuning the penalty",
    why: "Ridge penalizes each input by its scale, so unscaled yards (0-200) and target share (0-1) were treated very differently, and the penalty was fixed at 1.0.",
    result:
      "Scaling with a penalty tuned by season or each week stayed within noise for each week's top 20: ranking +0.005 and MAE -0.010 over 2023-2025, then -0.004 and +0.010 on 2026. The model is unchanged.",
  },
  {
    date: "2026-11-03",
    title: "Made the results easier to read",
    why: "A review pointed out that MAE figures for different player sets looked contradictory, and that the ranking metric was never named.",
    result:
      "Each MAE now says which players and seasons it covers, ranking is named as Spearman rank correlation, and a How it works section lists the seven models. The test run leads the page until four live weeks are scored.",
  },
  {
    date: "2026-11-02",
    title: "First production deployment",
    why: "The site is meant to show how the model is built and re-evaluated, so publishing it doesn't need to wait for a perfect model.",
    result:
      "The site is deployed on Vercel, and live prediction tracking keeps running in public. Scoring against the passing bar continues as weeks finish.",
  },
  {
    date: "2026-11-02",
    title: "Tested better ways to project touchdowns",
    why: "Touchdowns cause many of the biggest points misses, so I tried count models, longer player history, expected touchdowns and red-zone targets.",
    result:
      "The best combination looked better on 2023-2025 but worse on 2026, so none were added. With so few touchdowns per game, they remain hard to predict.",
  },
  {
    date: "2026-11-02",
    title: "Security review before going public",
    why: "The deployment platform blocked the build over a critical cross-site scripting flaw in the web framework.",
    result:
      "Upgraded the framework rather than using the override to deploy anyway. Scanned the full git history for secrets, found none, and updated the build tools with known issues.",
  },
  {
    date: "2026-11-02",
    title: "Tested 10 groups of player-opportunity data",
    why: "The model ranks volume (catches 0.38) better than touchdowns (0.18), so better opportunity data looked like the next thing to try.",
    result:
      "None beat the normal week-to-week noise, so none were added. Expected production and teammates ruled out stay under consideration.",
  },
  {
    date: "2026-11-02",
    title: "Tested past prediction errors and other algorithms",
    why: "To find out whether the model could learn from how far off it had been, or whether a more complex algorithm would do better.",
    result:
      "Neither clearly improved on Ridge regression across 2023-2025 and 2026, so the simpler model stayed. Touchdowns account for many of the biggest misses.",
  },
  {
    date: "2026-11-02",
    title: "Replaced a ranking target that was wrong",
    why: "I had set a fixed ranking score of 0.30. Over 2023-2025, a 4-week average swung from 0.05 to 0.37, so passing would have been largely luck.",
    result:
      "The model must now beat a simple last-3-games average, which it did in 80% of past 4-week windows. Prediction tracking now scores against this bar.",
  },
  {
    date: "2026-11-02",
    title: "Added next-game context the correct way",
    why: "Home or away, dome and betting lines had been removed because training used the game just played, while predictions used the next game.",
    result:
      "Training now uses the game being predicted. Replaying 2023-2025 week by week for each week's top 20 receivers, ranking rose from 0.241 to 0.258 and MAE fell from 6.712 to 6.673: a small gain, but the only input that helped in both periods tested.",
  },
  {
    date: "2026-11-02",
    title: "Started saving predictions before kickoff",
    why: "Scoring a model on past games is useful, but only predictions saved in advance prove what it could really do.",
    result:
      "Each prediction is committed to the public repository and freezes at kickoff, so the history shows it wasn't edited afterwards. Scoring begins with week 9 of 2026.",
  },
  {
    date: "2026-11-01",
    title: "Corrected the baseline and switched to official scoring",
    why: "Averages were skipping each player's latest game, and the points formula left out rushing, fumbles and 2-point conversions.",
    result:
      "Across every WR game of the 2025 season, baseline MAE improved from 4.97 to 4.94 and the model's from 4.68 to 4.67. This includes low-usage receivers, so it runs lower than top-20 figures. Points now match official PPR totals.",
  },
  {
    date: "2026-11-01",
    title: "Removed weather from the model",
    why: "Game-time weather isn't known before kickoff, which conflicts with the project's rule against using future information.",
    result:
      "Accuracy was unchanged across every WR game of 2025 (MAE 4.676 vs 4.675), and usable training rows rose from 6,117 to 10,640.",
  },
];
