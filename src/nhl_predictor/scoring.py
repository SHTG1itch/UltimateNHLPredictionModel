"""Bayesian matchup scoring with separate regulation and extra-time outcomes."""

from __future__ import annotations

from collections import deque
from datetime import date
from math import exp, sqrt
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from .random_matrix import SpectralDiagnostics, clean_covariance


_GOAL_COUNTS = np.arange(1, 32)
_TACTICS = np.array([0.75, 1.25])


def regulation_probabilities(home_rate: float, away_rate: float) -> tuple[float, float]:
    """Return the home regulation win and regulation tie probabilities."""
    home_pmf = np.cumprod(np.r_[exp(-home_rate), home_rate / _GOAL_COUNTS])
    away_pmf = np.cumprod(np.r_[exp(-away_rate), away_rate / _GOAL_COUNTS])
    return float(home_pmf[1:] @ away_pmf.cumsum()[:-1]), float(home_pmf @ away_pmf)


def _late_tie_strategy(
    home_rate: float, away_rate: float, overtime_home: float, playoffs: bool,
) -> tuple[float, float]:
    """Return the change in regulation home wins and ties from mixed tactics."""
    # A team can protect or press. Pressing raises its scoring rate and gives
    # the opponent more counterattack space. Rows are home actions, columns away.
    home_hazard = (home_rate / 12.0) * np.outer(_TACTICS, np.sqrt(_TACTICS))
    away_hazard = (away_rate / 12.0) * np.outer(np.sqrt(_TACTICS), _TACTICS)
    hazard = home_hazard + away_hazard
    no_goal = np.exp(-hazard)
    home_first = -np.expm1(-hazard) * home_hazard / hazard
    away_first = 1.0 - no_goal - home_first
    win_payoff = 1.0 if playoffs else 2.0
    tie_payoff = 0.0 if playoffs else 1.0
    home_payoff = win_payoff * home_first + (tie_payoff + overtime_home) * no_goal
    away_payoff = win_payoff * away_first + (tie_payoff + 1.0 - overtime_home) * no_goal
    home_gain = home_payoff[1, :] - home_payoff[0, :]
    away_gain = away_payoff[:, 1] - away_payoff[:, 0]
    # Entropy-regularized best responses model uncertain tactical choices.
    home_press = away_press = 0.5
    temperature = 0.035 * win_payoff
    for _ in range(8):
        dh = home_gain[0] + away_press * (home_gain[1] - home_gain[0])
        da = away_gain[0] + home_press * (away_gain[1] - away_gain[0])
        home_press, away_press = 1.0 / (1.0 + exp(-dh / temperature)), 1.0 / (1.0 + exp(-da / temperature))
    home_mix, away_mix = [1.0 - home_press, home_press], [1.0 - away_press, away_press]
    neutral_no_goal = exp(-(home_rate + away_rate) / 12.0)
    neutral_home = (1.0 - neutral_no_goal) * home_rate / (home_rate + away_rate)
    _, still_tied = regulation_probabilities(home_rate * 11.0 / 12.0, away_rate * 11.0 / 12.0)
    return (
        still_tied * (float(home_mix @ home_first @ away_mix) - neutral_home),
        still_tied * (float(home_mix @ no_goal @ away_mix) - neutral_no_goal),
    )


class BayesianScoring:
    """Online Gaussian posterior for attack, defense and matchup scoring rates.

    The goal likelihood is Poisson with a log link. Expected goals are a second
    observation of chance generation, tempered because goals and xG share shots.
    """

    def __init__(
        self,
        teams: Iterable[str],
        *,
        daily_variance: float = 0.000003,
        xg_weight: float = 9.0,
        offseason_retention: float = 0.65,
        matchup_variance: float = 0.10,
        strategy_weight: float = 1.0,
        spectral_weight: float = 0.5,
    ) -> None:
        self.index = {team: i for i, team in enumerate(sorted(set(teams)))}
        if len(self.index) < 2:
            raise ValueError("at least two teams are required")
        if min(daily_variance, xg_weight, matchup_variance) < 0.0:
            raise ValueError("variances and xG weight must be nonnegative")
        if not all(0.0 <= value <= 1.0 for value in (
            offseason_retention, spectral_weight, strategy_weight,
        )):
            raise ValueError("retention and mixture weights must be in [0, 1]")
        self.team_count = len(self.index)
        self.isotropic = np.eye(2 * self.team_count)
        mean = [0.0] * (2 * self.team_count) + [np.log(3.0), 0.055, 0.0, 0.0]
        self.mean = np.asarray(mean)
        self.covariance = np.diag(
            [0.035] * (2 * self.team_count) + [0.04, 0.02, 0.025, matchup_variance]
        )
        self.daily_variance = daily_variance
        self.xg_weight = xg_weight
        self.offseason_retention = offseason_retention
        self.strategy_weight = strategy_weight
        self.spectral_weight = spectral_weight
        self.team_slice = np.s_[: 2 * self.team_count, : 2 * self.team_count]
        self.diffusion = self.isotropic * daily_variance
        self.innovations: deque[NDArray[np.float64]] = deque(maxlen=104)
        self.weekly_score = np.zeros(2 * self.team_count)
        self.weekly_information = np.zeros(2 * self.team_count)
        self.weekly_shared_information = np.zeros((self.team_count, self.team_count))
        self.null_windows: deque[NDArray[np.float64]] = deque(maxlen=104)
        self.week: tuple[int, int] | None = None
        self.spectral_diagnostics: SpectralDiagnostics | None = None
        # Power-play goals and chances, shorthanded goals and chances, games.
        self.special_teams = np.zeros((self.team_count, 5))
        self.last_date: date | None = None
        self.last_played: dict[str, date] = {}
        self.games_seen = 0
        # Beta prior for home win in extra time, split by NHL ruleset.
        self.extra_time = {False: [10.5, 9.5], True: [10.5, 9.5]}
        self.tie_rates = {False: [20.0, 16.0, 100.0], True: [20.0, 16.0, 100.0]}

    def start_new_season(self) -> None:
        team_dimensions = 2 * self.team_count
        self.mean[:team_dimensions] *= self.offseason_retention
        self.covariance[:team_dimensions, :] *= self.offseason_retention
        self.covariance[:, :team_dimensions] *= self.offseason_retention
        self.covariance[self.team_slice] += self.isotropic * 0.010
        self.special_teams *= self.offseason_retention
        self.last_played.clear()
        self.last_date = None

    def _advance(self, played_on: date) -> None:
        week = played_on.isocalendar()[:2]
        if week != self.week:
            self._close_week()
            self.week = week
        if self.last_date is not None:
            elapsed = (played_on - self.last_date).days
            if elapsed < 0:
                raise ValueError("games must be processed chronologically")
            self.covariance[self.team_slice] += self.diffusion * elapsed
        self.last_date = played_on

    def _close_week(self) -> None:
        if not self.spectral_weight:
            return
        active = self.weekly_information > 0.0
        if np.count_nonzero(active) >= 1.5 * self.team_count:
            # Conditional score variance scales with exposure. Account for
            # sparse team schedules before estimating the innovation spectrum.
            exposure = np.sqrt(np.maximum(self.weekly_information, 1e-8))
            standardized = self.weekly_score / exposure
            self.innovations.append(standardized)
            teams = self.team_count
            null = np.diag(active.astype(float))
            cross = self.weekly_shared_information / np.outer(exposure[:teams], exposure[teams:])
            null[:teams, teams:] = cross
            null[teams:, :teams] = cross.T
            self.null_windows.append(null)
            if len(self.innovations) >= 2 * self.team_count:
                # The same scoring observation drives the attack and defense
                # innovations. Remove this schedule-implied dependence before
                # testing which eigenvalues exceed the independent-noise bulk.
                null_values, basis = np.linalg.eigh(np.mean(self.null_windows, axis=0))
                estimable = null_values > 0.05
                basis = basis[:, estimable]
                whitened = np.asarray(self.innovations) @ (basis / np.sqrt(null_values[estimable]))
                cleaned, self.spectral_diagnostics = clean_covariance(whitened, unit_noise=False)
                cleaned = self.isotropic + basis @ (cleaned - np.eye(cleaned.shape[0])) @ basis.T
                scale = self.daily_variance / float(np.diag(cleaned).mean())
                self.diffusion = (
                    (1.0 - self.spectral_weight) * self.isotropic * self.daily_variance
                    + self.spectral_weight * cleaned * scale
                )
        self.weekly_score.fill(0.0)
        self.weekly_information.fill(0.0)
        self.weekly_shared_information.fill(0.0)

    def _features(
        self, attack: str, defense: str, played_on: date, *, home: bool,
    ) -> NDArray[np.float64]:
        offense_i, defense_i = self.index[attack], self.index[defense]
        features = np.zeros(self.mean.size)
        features[offense_i] = features[self.team_count + defense_i] = 1.0
        previous = self.last_played.get(attack)
        defense_previous = self.last_played.get(defense)
        tired = previous is not None and (played_on - previous).days == 1
        defense_tired = defense_previous is not None and (played_on - defense_previous).days == 1
        pp_goals, pp_chances = self.special_teams[offense_i, :2]
        pk_goals, pk_chances, games = self.special_teams[defense_i, 2:]
        conversion = (pp_goals + 4.0) / (pp_chances + 20.0)
        allowance = (pk_goals + 4.0) / (pk_chances + 20.0)
        opportunities = (pk_chances + 15.0) / (games + 5.0)
        # Multiplicative contest between the attacking power play and the
        # opponent's penalty kill, weighted by the opponent's penalty exposure.
        special_teams_edge = opportunities * (conversion * allowance / 0.20) - 0.60
        features[-4:] = (1.0, 1.0 if home else -1.0, int(defense_tired) - int(tired), special_teams_edge)
        return features

    def predict_details(
        self, home: str, away: str, played_on: date, *, playoffs: bool = False,
    ) -> dict[str, float]:
        self._advance(played_on)
        home_features = self._features(home, away, played_on, home=True)
        away_features = self._features(away, home, played_on, home=False)
        rates = []
        for features in (home_features, away_features):
            log_mean = float(features @ self.mean)
            log_variance = float(features @ self.covariance @ features)
            rates.append(exp(log_mean + 0.5 * log_variance))
        home_regulation, tie = regulation_probabilities(*rates)
        strength = home_features - away_features
        contrast = float(strength @ self.mean)
        # A league-level Beta posterior anchors the extra-time home edge. A
        # smaller team-strength effect reflects the shorter deciding phase.
        favorable, unfavorable = self.extra_time[playoffs]
        overtime_home = 1.0 / (1.0 + (unfavorable / favorable) * exp(-0.5 * contrast))
        if self.strategy_weight:
            home_change, tie_change = _late_tie_strategy(*rates, overtime_home, playoffs)
            home_regulation += self.strategy_weight * home_change
            tie += self.strategy_weight * tie_change
        observed, predicted, games = self.tie_rates[playoffs]
        tie_odds_multiplier = observed * (games - predicted) / (predicted * (games - observed))
        calibrated_tie = tie_odds_multiplier * tie / (1.0 - tie + tie_odds_multiplier * tie)
        home_regulation *= (1.0 - calibrated_tie) / (1.0 - tie)
        return {
            "scoring_probability": home_regulation + calibrated_tie * overtime_home,
            "home_regulation_probability": home_regulation,
            "overtime_probability": calibrated_tie,
            "uncalibrated_overtime_probability": tie,
            "home_extra_time_probability": overtime_home,
            "home_expected_goals": rates[0],
            "away_expected_goals": rates[1],
            "scoring_margin_sd": sqrt(max(float(strength @ self.covariance @ strength), 0.0)),
        }

    def update(self, home: str, away: str, played_on: date, game: dict) -> None:
        self._advance(played_on)
        extra_time = bool(game.get("overtime"))
        playoffs = game.get("game_type") == 3
        forecast = self.predict_details(home, away, played_on, playoffs=playoffs)
        raw_tie = forecast["uncalibrated_overtime_probability"]
        self.tie_rates[playoffs][0] += extra_time
        self.tie_rates[playoffs][1] += raw_tie
        self.tie_rates[playoffs][2] += 1.0
        self.games_seen += 1
        xg_weight = self.xg_weight if game.get("xg_available") else 0.0
        for side, attack, defense in (("home", home, away), ("away", away, home)):
            features = self._features(attack, defense, played_on, home=side == "home")
            goals = min(game["home_score"], game["away_score"]) if extra_time else game[f"{side}_score"]
            rate = exp(float(features @ self.mean))
            # RT goals omit the deciding goal. The aggregate xG has no
            # period breakdown, so gently adjust the longer observation.
            xg = game.get(f"{side}_xg", 0.0) * (0.95 if extra_time else 1.0)
            gradient = goals + xg_weight * xg - (1.0 + xg_weight) * rate
            curvature = (1.0 + xg_weight) * rate
            attack_index, defense_index = self.index[attack], self.index[defense]
            indices = [attack_index, self.team_count + defense_index]
            if self.spectral_weight:
                self.weekly_score[indices] += gradient
                self.weekly_information[indices] += curvature
                self.weekly_shared_information[attack_index, defense_index] += curvature
            projected = self.covariance @ features
            step = projected / (1.0 + curvature * float(features @ projected))
            self.mean += gradient * step
            self.covariance -= curvature * np.outer(step, projected)
        for side, team in (("home", home), ("away", away)):
            self.last_played[team] = played_on
            fields = tuple(f"{side}_{field}" for field in (
                "pp_goals", "pp_opportunities", "pk_goals_against", "times_shorthanded",
            ))
            if all(field in game for field in fields):
                history = self.special_teams[self.index[team]]
                history *= 0.965
                history += [game[field] for field in fields] + [1.0]
        if extra_time:
            self.extra_time[playoffs][int(game["home_score"] < game["away_score"])] += 1
