import numpy as np
import polars as pl
import pytest

from wr_predictor.model import (
    evaluate_baseline,
    get_feature_columns,
    get_rushing_feature_columns,
    predict_stats,
    prepare_inference_frame,
    prepare_model_frame,
    split_by_season,
    train_and_evaluate_ridge,
    train_stat_models,
)
from wr_predictor.stats import PREDICTED_STATS, RUSHING_STATS, next_week_column

"""
Uses Pytest to verify the training and prediction helpers the daily refresh relies on.
All data is hand-written, so no network is used.
"""


def _frame(rows: int = 40) -> pl.DataFrame:
    """Small training frame: one receiving input, one rushing input, and a target for every predicted stat."""
    x = np.arange(rows, dtype=float)
    columns = {
        "player_id": [f"P{i % 4}" for i in range(rows)],
        "season": [2024 + i % 3 for i in range(rows)],
        "ppr_points_rolling_3": x,
        "carries_rolling_3": x % 5,
    }
    # Each target is a simple linear function of the inputs, so a fit has something to learn.
    columns.update({next_week_column(stat): 2 * x + 1 for stat in PREDICTED_STATS})
    return pl.DataFrame(columns)


def test_split_by_season_keeps_validation_seasons_out_of_training() -> None:
    """No row of a validation season may reach the training set, or validation would leak."""
    train, validation = split_by_season(_frame(), train_seasons=[2024, 2025], validation_seasons=[2026])
    assert set(train["season"]) == {2024, 2025}
    assert set(validation["season"]) == {2026}
    assert train.height + validation.height == _frame().height


def test_feature_columns_exclude_ids_and_targets_and_split_out_rushing() -> None:
    """Identifiers and next_week_* targets are never inputs; rushing columns go only to the rushing list."""
    frame = _frame().with_columns(pl.lit("WR").alias("season_type"))
    assert get_feature_columns(frame) == ["ppr_points_rolling_3"]
    assert get_rushing_feature_columns(frame) == ["carries_rolling_3"]


def test_prepare_model_frame_drops_rows_missing_a_feature_or_the_target() -> None:
    """A training row needs every input and a known result."""
    frame = pl.DataFrame(
        {
            "ppr_points_rolling_3": [1.0, None, 3.0],
            "next_week_ppr_points": [5.0, 6.0, None],
        }
    )
    cleaned = prepare_model_frame(frame, ["ppr_points_rolling_3"])
    assert cleaned["ppr_points_rolling_3"].to_list() == [1.0]


def test_prepare_inference_frame_keeps_rows_whose_target_is_unknown() -> None:
    """The game being projected hasn't happened, so a null target must not drop the row."""
    snapshot = pl.DataFrame(
        {
            "ppr_points_rolling_3": [1.0, None],
            "next_week_ppr_points": [None, None],
        }
    )
    cleaned = prepare_inference_frame(snapshot, ["ppr_points_rolling_3"])
    assert cleaned["ppr_points_rolling_3"].to_list() == [1.0]


def test_train_stat_models_gives_rushing_inputs_only_to_rushing_stats() -> None:
    """One model per stat; only carries and rushing_yards see the rushing columns."""
    models = train_stat_models(_frame(), ["ppr_points_rolling_3"], ["carries_rolling_3"])
    assert set(models) == set(PREDICTED_STATS)
    for stat, (model, columns) in models.items():
        expected = ["ppr_points_rolling_3", "carries_rolling_3"] if stat in RUSHING_STATS else ["ppr_points_rolling_3"]
        assert columns == expected
        assert model.n_features_in_ == len(expected)


def test_train_stat_models_skips_a_stat_whose_target_is_missing() -> None:
    """A stat with no target column gets no model instead of raising."""
    frame = _frame().drop(next_week_column("rec_td"))
    models = train_stat_models(frame, ["ppr_points_rolling_3"], ["carries_rolling_3"])
    assert "rec_td" not in models


def test_predict_stats_adds_a_column_per_model_and_floors_at_zero() -> None:
    """Every model adds pred_<stat>, and a negative linear prediction becomes 0."""
    models = train_stat_models(_frame(), ["ppr_points_rolling_3"], ["carries_rolling_3"])
    # Far below anything seen in training, so the fitted lines go negative here.
    rows = pl.DataFrame({"ppr_points_rolling_3": [-100.0, 10.0], "carries_rolling_3": [0.0, 0.0]})
    predicted = predict_stats(models, rows)
    for stat in PREDICTED_STATS:
        values = predicted[f"pred_{stat}"].to_list()
        assert values[0] == 0.0
        assert values[1] == pytest.approx(21.0, abs=0.5)


def test_evaluate_baseline_scores_the_three_game_average_against_the_result() -> None:
    """Errors of 1 and 3 give MAE 2 and RMSE sqrt(5)."""
    validation = pl.DataFrame({"ppr_points_rolling_3": [10.0, 10.0], "next_week_ppr_points": [11.0, 7.0]})
    scores = evaluate_baseline(validation)
    assert scores["mae"] == pytest.approx(2.0)
    assert scores["rmse"] == pytest.approx(5**0.5)


def test_train_and_evaluate_ridge_fits_a_learnable_relationship() -> None:
    """On a target that is an exact line of the input, the held-out error should be close to zero."""
    train, validation = split_by_season(_frame(), [2024, 2025], [2026])
    scores = train_and_evaluate_ridge(train, validation, ["ppr_points_rolling_3"])
    assert scores["mae"] < 0.1
    assert scores["rmse"] < 0.1
