import polars as pl

from wr_predictor.player_info import add_injury_status, add_player_info, defense_vs_wr, game_context, zero_out_projections
from wr_predictor.stats import NEUTRAL_TOTAL_LINE

"""
Uses Pytest to verify the display-only player details added to the website file.
All data is hand-written, so no network is used.
"""


def test_add_player_info_joins_details_and_keeps_players_missing_from_sources() -> None:
    rows = pl.DataFrame({"player_id": ["A", "B"], "team": ["SEA", "XXX"]})
    players = pl.DataFrame(
        {
            "gsis_id": ["A"],
            "headshot": ["https://img/a.png"],
            "jersey_number": ["11"],
            "birth_date": ["2002-02-14"],
            "height": [72],
            "weight": [197],
            "college_name": ["Ohio State"],
            "years_of_experience": [4],
        }
    )
    teams = pl.DataFrame({"team_abbr": ["SEA"], "team_logo_espn": ["https://logo/sea.png"]})
    stats = pl.DataFrame(
        {
            "player_id": ["A", "A", "A"],
            "season": [2026, 2026, 2025],
            "season_type": ["REG", "POST", "REG"],
            "targets": [10, 99, 99],
            "receptions": [7, 99, 99],
            "receiving_yards": [90.0, 99.0, 99.0],
            "receiving_tds": [1, 99, 99],
        }
    )

    result = add_player_info(rows, players, teams, stats, season=2026).sort("player_id")

    # Only 2026 regular-season games count toward the season totals.
    assert result.row(0, named=True) == {
        "player_id": "A",
        "team": "SEA",
        "headshot_url": "https://img/a.png",
        "jersey_number": "11",
        "birth_date": "2002-02-14",
        "height_inches": 72,
        "weight_lbs": 197,
        "college": "Ohio State",
        "years_exp": 4,
        "season_games": 1,
        "season_targets": 10,
        "season_rec": 7,
        "season_rec_yds": 90.0,
        "season_rec_td": 1,
        "team_logo_url": "https://logo/sea.png",
    }
    # A player missing from every source keeps their row, with empty details.
    assert result["headshot_url"][1] is None and result["team_logo_url"][1] is None


def test_game_context_renames_model_inputs_and_flags_stand_in_lines() -> None:
    # B's game has no posted line yet, so the model used the neutral stand-in total.
    ranked = pl.DataFrame(
        {
            "player_id": ["A", "B"],
            "next_is_home": [1, 0],
            "next_is_dome": [0, 1],
            "next_total_line": [47.5, NEUTRAL_TOTAL_LINE],
            "next_implied_total": [26.0, 22.35],
            "gameday": ["2026-11-08", "2026-11-09"],
            "gametime": ["13:00", "20:15"],
            "pred_ppr_points": [19.4, 12.1],
        }
    )

    result = game_context(ranked).sort("player_id")

    # Only the game columns come through, under the site's names.
    assert result.columns == [
        "player_id", "is_home", "is_dome", "game_total", "team_implied_total", "gameday", "gametime", "line_posted"
    ]
    assert result["game_total"].to_list() == [47.5, NEUTRAL_TOTAL_LINE]
    assert result["line_posted"].to_list() == [True, False]


def test_defense_vs_wr_averages_per_game_and_ranks_most_allowed_first() -> None:
    # DAL allows 10 + 20 = 30 in week 1 and 10 in week 2: 20 per game. NYG allows 25 per game.
    # The 2025 game and the playoff game must not count.
    stats = pl.DataFrame(
        {
            "opponent_team": ["DAL", "DAL", "DAL", "NYG", "NYG", "NYG"],
            "season": [2026, 2026, 2026, 2026, 2025, 2026],
            "season_type": ["REG", "REG", "REG", "REG", "REG", "POST"],
            "week": [1, 1, 2, 1, 1, 19],
            "fantasy_points_ppr": [10.0, 20.0, 10.0, 25.0, 99.0, 99.0],
        }
    )

    result = defense_vs_wr(stats, season=2026).sort("opponent_team")

    assert result["opp_wr_points_allowed"].to_list() == [20.0, 25.0]
    # NYG allows more, so it ranks 1st (the easier matchup).
    assert result["opp_wr_allowed_rank"].to_list() == [2, 1]


def test_add_injury_status_picks_worst_status_for_the_projected_week() -> None:
    dnp, limited, full = "Did Not Participate In Practice", "Limited Participation in Practice", "Full Participation in Practice"
    # One player per case, all projected for 2026 week 9.
    rows = pl.DataFrame(
        {"player_id": ["OUT", "DNPQ", "Q", "LIM", "OLD", "NONE", "REST"], "season": [2026] * 7, "week": [9] * 7}
    )
    injuries = pl.DataFrame(
        {
            "gsis_id": ["OUT", "DNPQ", "Q", "LIM", "OLD", "REST"],
            "season": [2026] * 6,
            # OLD's report is from last week, so it must not carry over.
            "week": [9, 9, 9, 9, 8, 9],
            "report_status": ["Out", "Questionable", "Questionable", None, "Out", None],
            "practice_status": [dnp, dnp, full, limited, dnp, dnp],
            "report_primary_injury": ["Knee", "Hamstring", "Ankle", None, "Knee", None],
            "practice_primary_injury": ["Knee", "Hamstring", "Ankle", "Toe", "Knee", "Not injury related - resting player"],
        }
    )

    result = add_injury_status(rows, injuries).sort("player_id")
    by_player = dict(zip(result["player_id"], result["injury_status"]))

    # Out beats DNP; DNP beats Questionable; Limited, a rest day and no report are healthy.
    assert by_player == {
        "DNPQ": "DNP", "LIM": None, "NONE": None, "OLD": None, "OUT": "Out", "Q": "Questionable", "REST": None
    }
    notes = dict(zip(result["player_id"], result["injury_note"]))
    assert notes["DNPQ"] == "Questionable · Did not practice · Hamstring"
    assert notes["LIM"] is None


def test_zero_out_projections_zeroes_out_and_doubtful_players_for_the_projected_week() -> None:
    """Out or Doubtful for the projected game: every pred_ column becomes 0, the row stays,
    and rank and baselines are untouched. Questionable and last week's Out keep projections."""
    ranked = pl.DataFrame(
        {
            "player_id": ["OUT", "DOUBT", "OLD", "NONE", "QUES"],
            "season": [2026] * 5,
            "week": [9] * 5,
            "rank": [1, 2, 3, 4, 5],
            "pred_ppr_points": [18.0, 12.0, 10.0, 8.0, 7.0],
            "pred_targets": [9.0, 6.0, 5.0, 4.0, 3.0],
            "ppr_points_rolling_3": [17.0, 11.0, 9.0, 7.0, 6.0],
        }
    )
    injuries = pl.DataFrame(
        {
            "gsis_id": ["OUT", "DOUBT", "OLD", "QUES"],
            "season": [2026] * 4,
            # OLD was Out last week, which must not carry over to week 9.
            "week": [9, 9, 8, 9],
            "report_status": ["Out", "Doubtful", "Out", "Questionable"],
            # String columns, as in real reports (an all-None column would be untyped).
            "practice_status": [
                "Did Not Participate In Practice",
                "Limited Participation in Practice",
                "Did Not Participate In Practice",
                "Limited Participation in Practice",
            ],
            "report_primary_injury": ["Knee", "Ankle", "Knee", "Hamstring"],
            "practice_primary_injury": ["Knee", "Ankle", "Knee", "Hamstring"],
        }
    )

    result = zero_out_projections(ranked, injuries).sort("rank")

    assert result["player_id"].to_list() == ["OUT", "DOUBT", "OLD", "NONE", "QUES"]
    assert result["pred_ppr_points"].to_list() == [0.0, 0.0, 10.0, 8.0, 7.0]
    assert result["pred_targets"].to_list() == [0.0, 0.0, 5.0, 4.0, 3.0]
    assert result["ppr_points_rolling_3"].to_list() == [17.0, 11.0, 9.0, 7.0, 6.0]
