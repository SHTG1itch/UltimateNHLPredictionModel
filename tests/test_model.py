from __future__ import annotations

import csv
import hashlib
import json
from datetime import date, timedelta
from io import BytesIO
from urllib.parse import parse_qs, urlparse

import numpy as np

from nhl_predictor.data import (
    FIELDS,
    GOALIE_FIELDS,
    SKATER_FIELDS,
    TEAM_STAT_FIELDS,
    XG_FIELDS,
    _aggregate_xg,
    _complete_shot_attempts,
    _decode_skaters,
    _fetch_stats_pages,
    _parse_schedule,
    read_games,
)
from nhl_predictor.cli import _file_metadata
from nhl_predictor.model import BayesianModelAverage, BayesianPlackettLuce, backtest, fit, forecast
from nhl_predictor.random_matrix import clean_covariance


def test_repeated_wins_raise_probability() -> None:
    model = BayesianPlackettLuce(["A", "B"], daily_process_variance=1e-6)
    day = date(2025, 1, 1)
    before = model.predict("A", "B", day)
    for offset in range(12):
        played_on = day + timedelta(days=offset)
        model.update("A", "B", played_on, True)
    after = model.predict("A", "B", day + timedelta(days=12))
    assert before == 0.5
    assert before < after < 1.0


def test_matchup_and_player_elos_use_only_prior_games() -> None:
    model = BayesianPlackettLuce(["A", "B"])
    day = date(2025, 1, 1)
    before = model.predict_details("A", "B", day)
    assert before["matchup_logit"] == 0.0
    assert before["home_player_elo"] == before["away_player_elo"] == 1500.0
    game = {
        "home_skaters": ((1, 1200, 1, 1, 2, 4), (2, 900, 0, 0, 0, 1)),
        "away_skaters": ((3, 1200, 0, 0, -1, 2), (4, 900, 0, 0, -1, 1)),
        "home_starter_goalie_id": 5,
        "home_starter_goals_against": 1,
        "home_starter_shots_against": 30,
        "away_starter_goalie_id": 6,
        "away_starter_goals_against": 3,
        "away_starter_shots_against": 28,
    }
    model.update("A", "B", day, True, game)
    after = model.predict_details("A", "B", day + timedelta(days=1))
    assert after["matchup_logit"] > 0.0
    assert after["home_player_elo"] > after["away_player_elo"]
    assert after["home_chemistry_elo"] > after["away_chemistry_elo"]
    assert model.player_elos[1] > model.player_elos[2]


def test_goalie_elo_uses_saves_above_average() -> None:
    model = BayesianPlackettLuce(
        ["A", "B"], player_k=0.0, raw_effect_scale=1.0, chemistry_k=0.0
    )
    game = {
        "home_skaters": ((1, 1200, 0, 0, 0, 0),),
        "away_skaters": ((2, 1200, 0, 0, 0, 0),),
        "home_starter_goalie_id": 3,
        "home_starter_goals_against": 1,
        "home_starter_shots_against": 30,
        "away_starter_goalie_id": 4,
        "away_starter_goals_against": 3,
        "away_starter_shots_against": 30,
    }
    model.update("A", "B", date(2025, 1, 1), True, game)
    assert np.isclose(model.player_elos[3], 1501.85)
    assert np.isclose(model.player_elos[4], 1499.85)


def test_rest_feature_only_penalizes_back_to_back_games() -> None:
    model = BayesianPlackettLuce(["A", "B"])
    played_on = date(2025, 1, 4)
    model.last_played = {"A": date(2025, 1, 3), "B": date(2025, 1, 1)}
    assert model._rest_feature("A", "B", played_on) == -1.0
    model.last_played["A"] = date(2025, 1, 2)
    assert model._rest_feature("A", "B", played_on) == 0.0
    later = date(2025, 1, 6)
    model.recent_games["A"] = [date(2025, 1, 1), date(2025, 1, 2)]
    model.recent_games["B"] = [date(2025, 1, 1)]
    assert model._rest_feature("A", "B", later) == -0.25


def test_overtime_result_has_smaller_posterior_update() -> None:
    regulation = BayesianPlackettLuce(["A", "B"])
    overtime = BayesianPlackettLuce(["A", "B"])
    near_tie = BayesianPlackettLuce(["A", "B"], overtime_credit=0.9)
    played_on = date(2025, 1, 1)
    regulation.update("A", "B", played_on, True, {"overtime": 0})
    overtime.update("A", "B", played_on, True, {"overtime": 1})
    near_tie.update("A", "B", played_on, True, {"overtime": 1})
    assert (
        regulation.mean[regulation.index["A"]]
        > overtime.mean[overtime.index["A"]]
        > near_tie.mean[near_tie.index["A"]]
    )


def test_log_margin_power_gives_a_blowout_more_evidence() -> None:
    ordinary = BayesianPlackettLuce(["A", "B"])
    margin_aware = BayesianPlackettLuce(["A", "B"], margin_scale=0.2)
    game = {"overtime": 0, "home_score": 5, "away_score": 1}
    played_on = date(2025, 1, 1)
    ordinary.update("A", "B", played_on, True, game)
    margin_aware.update("A", "B", played_on, True, game)
    assert margin_aware.mean[margin_aware.index["A"]] > ordinary.mean[ordinary.index["A"]]


def test_positive_part_james_stein_shrinks_team_signal() -> None:
    shrunk = BayesianPlackettLuce(
        ["A", "B", "C", "D"], team_prior_variance=1.0, james_stein_scale=1.0
    )
    raw = BayesianPlackettLuce(["A", "B", "C", "D"], team_prior_variance=1.0)
    played_on = date(2025, 1, 1)
    for model in (shrunk, raw):
        model.mean[model.index["A"]] = 0.5
        model.mean[model.index["B"]] = -0.5
        model.covariance *= 0.05
    shrunk_details = shrunk.predict_details("A", "B", played_on)
    raw_details = raw.predict_details("A", "B", played_on)
    assert np.isclose(shrunk_details["james_stein_factor"], 0.8)
    assert raw_details["james_stein_factor"] == 1.0
    assert shrunk_details["home_win_probability"] < raw_details["home_win_probability"]


def test_model_average_uses_fixed_validation_weights() -> None:
    model = BayesianModelAverage(["A", "B", "C", "D"], scoring_weight=0.0)
    played_on = date(2025, 1, 1)
    for member, direction in zip(model.members, (1.0, -1.0), strict=True):
        member.mean[member.index["A"]] = direction
        member.mean[member.index["B"]] = -direction
        member.covariance *= 1e-6
    details = model.predict_details("A", "B", played_on)
    assert details["possession_weight"] == 0.55
    assert details["fast_james_stein_weight"] == 0.45
    assert details["probability_temperature"] == 1.10
    assert details["home_win_probability"] > details["uncalibrated_probability"]
    model.update("A", "B", played_on, True)
    assert np.allclose(model.weights, [0.55, 0.45])


def test_model_average_includes_scoring_after_first_result() -> None:
    model = BayesianModelAverage(["A", "B"])
    day = date(2025, 1, 1)
    model.update("A", "B", day, True, {"home_score": 3, "away_score": 2})
    result = model.predict_details("A", "B", day + timedelta(days=1))
    components = ("possession", "fast_james_stein", "scoring")
    assert np.isclose(sum(result[f"{name}_weight"] for name in components), 1.0)
    assert result["scoring_weight"] > 0.0
    mixture = sum(result[f"{name}_weight"] * result[f"{name}_probability"] for name in components)
    assert np.isclose(result["uncalibrated_probability"], mixture)


def test_backtest_predicts_before_learning_result() -> None:
    games = [
        {
            "game_id": i,
            "season": 20242025,
            "start_time_utc": f"2025-01-{i:02d}T00:00:00Z",
            "game_date": f"2025-01-{i:02d}",
            "home_team": "A",
            "away_team": "B",
            "home_score": 3,
            "away_score": 1,
        }
        for i in range(1, 5)
    ]
    predictions, metrics = backtest(games)
    assert predictions[0]["home_win_probability"] == 0.5
    assert (
        predictions[0]["home_win_epistemic_lower"]
        < predictions[0]["home_win_probability"]
        < predictions[0]["home_win_epistemic_upper"]
    )
    assert predictions[-1]["home_win_probability"] > predictions[1]["home_win_probability"]
    assert metrics["games"] == 4
    assert set(("home_rate_log_loss", "elo_log_loss")) <= metrics.keys()
    assert "season_20242025_log_loss" in metrics


def test_backtest_can_train_on_unscored_warmup_seasons() -> None:
    games = [
        {
            "game_id": i,
            "season": 20232024 if i < 3 else 20242025,
            "start_time_utc": f"2024-01-0{i}T00:00:00Z",
            "game_date": f"2024-01-0{i}",
            "home_team": "A",
            "away_team": "B",
            "home_score": 3,
            "away_score": 1,
        }
        for i in range(1, 4)
    ]
    predictions, metrics = backtest(games, evaluation_start_season=20242025)
    assert len(predictions) == metrics["games"] == 1
    assert predictions[0]["home_win_probability"] > 0.5
    assert "season_20232024_log_loss" not in metrics


def test_backtest_withholds_all_same_date_results() -> None:
    early = {
        "game_id": 1, "season": 20242025, "game_date": "2025-01-01",
        "start_time_utc": "2025-01-01T22:00:00Z", "home_team": "A", "away_team": "B",
        "home_score": 3, "away_score": 1,
    }
    late = {
        **early, "game_id": 2, "start_time_utc": "2025-01-02T00:00:00Z",
        "home_team": "C", "away_team": "D",
    }
    changed = {**early, "home_score": 0}
    predictions, _ = backtest([late, early])
    counterfactual, _ = backtest([changed, late])
    for key in ("home_win_probability", "home_rate_probability", "elo_probability"):
        assert predictions[1][key] == counterfactual[1][key]


def test_mp_cleaner_is_positive_definite_and_detects_signal() -> None:
    rng = np.random.default_rng(7)
    common = rng.normal(size=(500, 1))
    observations = rng.normal(size=(500, 8))
    observations[:, :2] += 2.5 * common
    covariance, diagnostics = clean_covariance(observations)
    assert np.linalg.eigvalsh(covariance).min() > 0
    assert diagnostics.signal_eigenvalues >= 1
    assert diagnostics.noise_eigenvalues + diagnostics.signal_eigenvalues == 8


def test_backtest_exposes_spectral_diagnostics_after_enough_weeks() -> None:
    games = [
        {
            "game_id": offset,
            "season": 20242025,
            "start_time_utc": f"2025-01-{1 + 7 * offset:02d}T00:00:00Z",
            "game_date": f"2025-01-{1 + 7 * offset:02d}",
            "home_team": "A",
            "away_team": "B",
            "home_score": 3,
            "away_score": 2,
        }
        for offset in range(5)
    ]
    _, metrics = backtest(games)
    assert metrics["mp_noise_eigenvalues"] + metrics["mp_signal_eigenvalues"] == 2


def test_enriched_game_csv_is_typed(tmp_path) -> None:
    path = tmp_path / "games.csv"
    row = {field: 0 for field in FIELDS}
    row.update(
        game_id=1,
        season=20242025,
        game_type=2,
        game_date="2025-01-01",
        start_time_utc="2025-01-01T00:00:00Z",
        home_team="A",
        away_team="B",
        home_score=3,
        away_score=2,
        xg_available=1,
        home_skaters="1:1200:1:0:2:4",
        away_skaters="2:1100:0:1:-1:2",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(row)

    parsed = read_games(path)[0]
    assert isinstance(parsed["game_id"], int)
    assert isinstance(parsed["xg_available"], int)
    assert all(isinstance(parsed[field], int) for field in GOALIE_FIELDS)
    assert all(isinstance(parsed[field], tuple) for field in SKATER_FIELDS)
    assert all(isinstance(parsed[field], float) for field in (*TEAM_STAT_FIELDS, *XG_FIELDS))

    metadata = _file_metadata(str(path))
    assert metadata["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert metadata["bytes"] == path.stat().st_size


def test_skater_lineup_parser_validates_and_types_compact_rows() -> None:
    assert _decode_skaters("7:1200:1:2:-1:4") == ((7, 1200, 1, 2, -1, 4),)
    with np.testing.assert_raises_regex(ValueError, "duplicate player"):
        _decode_skaters("7:1200:1:2:-1:4;7:900:0:0:0:1")


def test_missing_historical_shot_attempts_are_reconstructed() -> None:
    stats = {
        (1, "H"): {"shots": 30.0, "missed_shots": 10.0, "blocked_shots": 8.0, "shot_attempts": None},
        (1, "R"): {"shots": 25.0, "missed_shots": 7.0, "blocked_shots": 12.0, "shot_attempts": None},
    }
    _complete_shot_attempts(stats)
    assert stats[(1, "H")]["shot_attempts"] == 52.0
    assert stats[(1, "R")]["shot_attempts"] == 40.0


def test_stats_report_paginates_through_server_row_cap(monkeypatch) -> None:
    steps = []
    rows = [{"gameId": 1, "homeRoad": "H"}, {"gameId": 1, "homeRoad": "R"}]

    def capped_report(request, *, timeout):
        query = parse_qs(urlparse(request.full_url).query)
        start = int(query["start"][0])
        steps.append(start)
        return BytesIO(json.dumps({"total": len(rows), "data": rows[start:start + 1]}).encode())

    monkeypatch.setattr("nhl_predictor.data.urlopen", capped_report)
    assert _fetch_stats_pages("https://api.nhle.com/stats/rest/en/team/summary", "test", 1.0, "0.2") == rows
    assert steps == [0, 1]


def test_shots_are_compacted_to_game_team_expected_goals() -> None:
    rows = [
        {"season": "2024", "game_id": "20001", "isHomeTeam": "1.0", "xGoal": "0.2"},
        {"season": "2024", "game_id": "20001", "isHomeTeam": "1.0", "xGoal": "0.3"},
        {"season": "2024", "game_id": "20001", "isHomeTeam": "0.0", "xGoal": "0.1"},
    ]
    assert _aggregate_xg(rows) == {
        (2024020001, "H"): 0.5,
        (2024020001, "R"): 0.1,
    }


def test_current_boxscore_enters_form_only_after_update() -> None:
    model = BayesianPlackettLuce(["A", "B"])
    played_on = date(2025, 1, 1)
    before = model.form.copy()
    model.predict("A", "B", played_on)
    assert np.array_equal(model.form, before)

    game = {
        "home_score": 4,
        "away_score": 2,
        "home_shots": 35,
        "away_shots": 25,
        "home_pp_goals": 1,
        "home_pp_opportunities": 3,
        "home_pk_goals_against": 0,
        "home_times_shorthanded": 2,
        "home_shot_attempts": 65,
        "away_pp_goals": 0,
        "away_pp_opportunities": 2,
        "away_pk_goals_against": 1,
        "away_times_shorthanded": 3,
        "away_shot_attempts": 50,
        "home_xg": 3.2,
        "away_xg": 2.1,
        "xg_available": 1,
    }
    model.update("A", "B", played_on, True, game)
    assert model.form[model.index["A"], 0] == 4
    assert model.form[model.index["B"], 0] == 2
    assert model.form[model.index["A"], 10] == 3.2
    assert model.form[model.index["A"], 12] == 4


def test_future_schedule_parser_and_forecast() -> None:
    payload = {
        "gameWeek": [
            {
                "date": "2025-10-10",
                "games": [
                    {
                        "id": 2,
                        "season": 20252026,
                        "gameType": 2,
                        "startTimeUTC": "2025-10-10T23:00:00Z",
                        "homeTeam": {"abbrev": "A"},
                        "awayTeam": {"abbrev": "B"},
                    },
                    {"id": 99, "gameType": 1, "gameDate": "2025-10-11"},
                ]
            }
        ]
    }
    schedule = _parse_schedule(payload, "2025-10-10")
    history = [
        {
            "game_id": 1,
            "season": 20242025,
            "game_date": "2025-04-01",
            "start_time_utc": "2025-04-01T23:00:00Z",
            "home_team": "A",
            "away_team": "B",
            "home_score": 3,
            "away_score": 2,
        }
    ]
    predictions = forecast(history, schedule)
    assert predictions[0]["game_id"] == 2
    assert 0.0 < predictions[0]["home_win_probability"] < 1.0


def test_forecast_rejects_historical_schedule() -> None:
    history = [
        {
            "game_id": 1,
            "game_date": "2025-01-02",
            "start_time_utc": "2025-01-02T00:00:00Z",
            "home_team": "A",
            "away_team": "B",
            "home_score": 3,
            "away_score": 2,
        }
    ]
    schedule = [
        {
            "game_id": 2,
            "game_date": "2025-01-01",
            "start_time_utc": "2025-01-01T00:00:00Z",
            "home_team": "A",
            "away_team": "B",
        }
    ]
    with np.testing.assert_raises_regex(ValueError, "after every training result"):
        forecast(history, schedule)


def test_utah_inherits_arizona_history() -> None:
    history = [
        {
            "game_id": 1,
            "season": 20232024,
            "game_date": "2024-04-01",
            "start_time_utc": "2024-04-01T00:00:00Z",
            "home_team": "ARI",
            "away_team": "B",
            "home_score": 3,
            "away_score": 2,
        }
    ]
    model, _ = fit(history, extra_teams=("UTA",), model_average=False)
    assert "UTA" in model.index and "ARI" not in model.index
