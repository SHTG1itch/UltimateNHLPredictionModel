from datetime import date, timedelta

import numpy as np

from nhl_predictor.scoring import BayesianScoring, _late_tie_strategy, regulation_probabilities


def test_regulation_outcomes_partition_probability() -> None:
    home, tie = regulation_probabilities(3.5, 2.5)
    away, reverse_tie = regulation_probabilities(2.5, 3.5)
    assert home > away
    assert np.isclose(tie, reverse_tie)
    assert np.isclose(home + away + tie, 1.0)


def test_regular_season_point_changes_late_tie_incentives() -> None:
    home, tie = _late_tie_strategy(3.0, 3.0, 0.5, False)
    _, playoff_tie = _late_tie_strategy(3.0, 3.0, 0.5, True)
    assert tie > playoff_tie
    assert np.isclose(home, -tie / 2.0)


def test_extra_time_winner_does_not_change_regulation_posterior() -> None:
    models = [BayesianScoring(["A", "B"], strategy_weight=0.0) for _ in range(2)]
    played_on = date(2025, 1, 1)
    for model, scores in zip(models, [(3, 2), (2, 3)], strict=True):
        model.update("A", "B", played_on, {
            "overtime": True, "home_score": scores[0], "away_score": scores[1],
        })
    np.testing.assert_allclose(models[0].mean, models[1].mean)
    next_day = played_on + timedelta(days=1)
    first, second = (model.predict_details("A", "B", next_day) for model in models)
    assert first["overtime_probability"] == second["overtime_probability"]
    assert first["home_regulation_probability"] == second["home_regulation_probability"]
    assert first["scoring_probability"] > second["scoring_probability"]


def test_scoring_diffusion_uses_prior_weeks_and_stays_positive_definite() -> None:
    teams = ["A", "B", "C", "D"]
    model = BayesianScoring(teams)
    first_week = date(2025, 1, 6)
    for offset in range(8):
        day = first_week + timedelta(weeks=offset)
        for i, home in enumerate(teams):
            away = teams[(i + 1 + offset % 3) % len(teams)]
            model.update(home, away, day, {"home_score": 2 + offset % 3, "away_score": 1})
    assert model.spectral_diagnostics is None
    next_week = first_week + timedelta(weeks=8)
    model.predict_details("A", "B", next_week)
    diagnostics = model.spectral_diagnostics
    assert diagnostics is not None and diagnostics.samples == 8
    assert diagnostics.noise_eigenvalues + diagnostics.signal_eigenvalues == diagnostics.features
    assert np.linalg.eigvalsh(model.diffusion).min() > 0.0
    assert np.isclose(np.diag(model.diffusion).mean(), model.daily_variance)
