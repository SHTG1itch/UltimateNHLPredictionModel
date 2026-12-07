# Ultimate NHL Prediction Model

A reproducible Python model for pre-game NHL win probabilities. It combines
sequential Bayesian Plackett-Luce likelihoods with validation-weighted model
averaging, positive-part James-Stein shrinkage, player and lineup-chemistry Elo,
and a Bayesian scoring model. The scoring model accounts for opponent-specific
special teams, strategic incentives in late ties, and Marchenko–Pastur
denoising of the covariance used to update team strengths.

## Statistical model

For home team $h$ and away team $a$, the two-item Plackett-Luce likelihood
(the Bradley-Terry special case) is

$$
P(h \succ a) = \sigma(s_h - s_a + \boldsymbol{\beta}^{T}\mathbf{x}_{ha}).
$$

The context vector contains home ice, schedule fatigue, and rolling contrasts
for expected-goal share, shot share, special teams, total-shot-attempt share
(SAT/Corsi), finishing above xG, goals saved above xG, prior-lineup strength,
pair chemistry, and head-to-head residuals. Every rolling rate uses conservative
league-average pseudo-counts and exponentially decayed
sufficient statistics. Current-game statistics never enter its own prediction.
The SAT contrast is scaled by 0.44 after corrected-history validation.

Schedule fatigue is computed entirely from prior game dates. If $B_i$ marks a
back-to-back and $N_{i,5}$ is team $i$'s number of prior games in the last
five days, its scalar cost is

$$
F_i=B_i+0.25\max(N_{i,5}-1,0),
$$

and the model receives $F_a-F_h$. Validation rejected treating every extra
off-day as distinct; the back-to-back plus congestion representation was both
simpler and more accurate.

Arizona and Utah share one internal franchise key so Utah inherits the prior
hockey evidence instead of starting from zero. This matches the NHL's transfer
of the Coyotes' full roster, reserve list, draft picks, and hockey operations to
the Utah franchise in 2024 ([NHL Public Relations](https://www.nhl.com/utah/news/nhl-bog-approves-establishment-of-new-franchise-in-utah-x8485)).

The latent team strengths and context coefficients have a multivariate Gaussian
posterior. If $\mathbf{m}$ and $\mathbf{C}$ are the prior mean and covariance,
the local logistic curvature is $w=p(1-p)$, and one online Laplace step uses

$$
\mathbf{C}' = \mathbf{C} -
\frac{w(\mathbf{C}\mathbf{x})(\mathbf{C}\mathbf{x})^T}
{1 + w\mathbf{x}^T\mathbf{C}\mathbf{x}}, \qquad
\mathbf{m}' = \mathbf{m} + \mathbf{C}'\mathbf{x}(y-p).
$$

This rank-one Sherman-Morrison form avoids a matrix inverse per game. Posterior
predictions integrate uncertainty with MacKay's logistic-Gaussian approximation
$\sigma(\mu/\sqrt{1+\pi\sigma^2/8})$. Team ratings partially pool 60% toward
their previous value between seasons, while covariance increases to represent
roster turnover. The initial team prior variance is 0.20 and daily diffusion is
$10^{-7}$, both selected conservatively to avoid early-season overconfidence
and unsupported day-to-day drift.

### Player, chemistry, and matchup Elo

Every observed skater and starting goalie begins at 1,500 Elo. A forecast uses
only the team's last completed-game lineup: skaters receive time-on-ice weights,
their weighted Elo supplies 80% of lineup strength, and the last observed starter
supplies 20%. The current game's participants remain unavailable until after its
forecast. Skater $i$'s postgame update is

$$
R_i' = R_i + 6(y-p)n w_i
+0.65\operatorname{clip}(q_i-w_i\textstyle\sum_j q_j,-2,2),
$$

where $nw_i$ adjusts the team-result residual for usage and
$q_i=G_i+0.7A_i+0.08S_i+0.15\,\mathrm{plusminus}_i$ is raw effectiveness.
Goalies receive the team residual plus a bounded saves-above-90.5% update.
Thus a player's Elo combines results and individual effectiveness without using
future roster knowledge.

Every pair of players that appears together also receives a 0.50-scaled result
residual. The last lineup's mean pair value is its chemistry Elo, so a proven
unit can outrank an equal collection of individually strong but unproven players.
Individual and pair ratings retain 60% across an offseason. Ledger rows expose
home/away player Elo, chemistry Elo, latent team Elo, and their learned combined
overall Elo; the final run learned 1,857 player ratings and 76,173 pair ratings.

For repeated opponents, the model stores the decayed residual between the prior
result and its pregame expectation, rather than double-counting raw wins already
explained by team strength. A 0.50 meeting decay, two-game prior, and 0.01 scale
retain persistent matchup surprises while strongly shrinking rivalry noise.

### James-Stein shrinkage and model averaging

The CLI averages three specifications with complementary sources of evidence.

1. `possession` uses xG share, shot share, and SAT share with 0.94 form decay,
   a half-life of about 11 team games.
2. `fast_james_stein` uses the full six-feature context with 0.80 form decay,
   a half-life of about three team games, tempered James-Stein team effects, and
   conservative score-margin evidence.
3. `scoring` learns team attack and defense from goals and expected goals and
   models regulation and extra time separately.

For the second member, let $p$ be the number of teams, $\mathbf{s}$ their
posterior means, and
$\bar v=\operatorname{tr}(\mathbf{C}_{s})/p$ their pooled posterior variance.
The positive-part estimator used at prediction time is

$$
\kappa = \max\!\left(0, 1-
\rho\frac{(p-2)\bar v}{\sum_i(s_i-\bar s)^2}\right), \qquad
\tilde s_i=\bar s+\kappa(s_i-\bar s),
$$

with $\rho=0.22$. The theorem's $p\ge3$ boundary is enforced, and
$\rho=0$ is the exact no-shrinkage ablation. Shrinkage changes forecasts but
does not destructively overwrite the learned posterior. The classical
$\rho=1$ coefficient was far too strong for correlated, evolving NHL ratings;
it remains an audited rejection rather than being retained for its name.

Let $p_{k,t}$ be member $k$'s pre-game probability. The raw mixture is

$$
q_t=0.195p_{\mathrm{possession},t}
+0.455p_{\mathrm{fast},t}+0.35p_{\mathrm{scoring},t}.
$$

The reported probability is $\hat p_t=\sigma(1.20\operatorname{logit}(q_t))$.
Each ledger row records the calibrated and raw probabilities, three member
probabilities, and their weights. `--legacy-model` uses the previous two-member
weights of 0.55 and 0.45 and temperature of 1.10.

Every ledger row also reports a moment-matched latent log-odds margin and
standard deviation. The approximate 95% epistemic bounds apply the calibrated
logistic link to $\mu \pm 1.96\sigma_m$ and describe parameter uncertainty in
the underlying win propensity.

Overtime and shootout results are near-ties: the possession member uses a 0.70
power likelihood and the fast member uses 0.40. In the fast James-Stein member,
the rating target is also softened to 0.90 for the winner and 0.10 for the
loser, a conservative Davidson-inspired tie treatment; the moneyline evaluation
target remains the actual winner. That member's regulation evidence is
multiplied by

$$
1 + 0.35\log(\max(|G_h-G_a|,1)),
$$

so a blowout carries somewhat more rating information without growing linearly
with score margin. The possession member omits this term, allowing model
averaging to protect forecasts when margin is misleading.

### Regulation scoring and strategic ties

For attack $i$ and defense $j$, the model learns the log scoring rate
$\log\lambda_{ij}=b+\alpha_i+\delta_j+\boldsymbol{\beta}^{T}\mathbf{x}_{ij}$.
The context includes home ice, back-to-back fatigue, and the power play's
conversion rate against the opponent's penalty kill. Smoothed conversion and
allowance rates combine multiplicatively and scale with the opponent's penalty
exposure. A Gaussian posterior is updated using a Poisson working likelihood.
The expected-goals term receives nine times the weight of realized goals when
available. This is a validation-tuned likelihood weight for correlated evidence.
For an overtime or shootout game, the regulation goals are the tied score at
60 minutes. The aggregate xG observation is downweighted by 5% for its extra
playing time because this dataset has no period-level xG.

The model splits the probability of an eventual home win into two paths.

$$
P(\text{home wins})=P(\text{home wins in regulation})
+P(\text{tied after regulation})P(\text{home wins in extra time}\mid\text{tie}).
$$

Poisson scoring rates give the initial regulation probabilities. If tied with
five minutes remaining, both teams can protect or press. Pressing raises both
own scoring and counterattack exposure. The model computes next-goal
probabilities for each action pair and iterates logit best responses so each
team's tactics depend on the other's. The regular-season payoff includes the
guaranteed point for reaching overtime, while the playoff payoff is the
probability of winning the game. Tactical inputs are modeled assumptions
because the CSV only gives aggregate outcomes. [NHL Rule 84](https://media.nhl.com/site/asset/public/ext/2025-26/2025-26Rules.pdf#page=140)
and [McKelvey and Palfrey (1995)](https://doi.org/10.1006/game.1995.1023) supply
the rules and the logit best-response framework.

Separate Beta posteriors for regular-season and playoff extra time estimate
the conditional home edge, with a smaller team-strength term than in
regulation. Prior games also calibrate the probability of a regulation tie.
The prediction ledger includes both regulation and overtime probabilities,
the conditional home extra-time probability, and the scoring rates.

## Walk-forward protocol

The 2019-20 and 2020-21 seasons are unscored warm-up history. They initialize
the sequential state before the fixed five-season evaluation window; they are
never included in its metrics. Evaluation then follows the information order
of a live prediction:

1. Group games by NHL schedule date and sort each slate by official UTC start time.
2. Predict the entire slate using completed games from earlier schedule dates.
3. Record the mixture probability, member probabilities and weights, baselines,
   and proper scoring rules.
4. Update the posteriors, rolling strategy, player Elo, pair chemistry, matchup
   history, and last-known lineup after recording the slate.

Start times alone cannot establish when an overlapping game ended. Withholding
same-date results makes the benchmark reproducible without finalization
timestamps. Binary log loss is the primary metric because it rewards calibration and
penalizes unjustified certainty; Brier score and winner accuracy are also
reported. The prediction ledger makes every forecast auditable.

## Marchenko-Pastur and Wigner

The scoring model aggregates attack and defense innovations by completed week
and normalizes them by scoring exposure. One goal drives both the attack and
the opponent's defense innovation, so the schedule alone creates covariance.
The model whitens that shared-observation covariance before comparing eigenvalues
with the Marchenko–Pastur upper edge.

$$
\lambda_+ = \widehat{\sigma}_\mathrm{noise}^{2}
\left(1+\sqrt{\frac{p}{n-1}}\right)^2.
$$

Here $p$ is the number of retained attack and defense directions, and $n$ is
the number of completed weeks in the rolling window. The fitted bulk variance
$\widehat{\sigma}_\mathrm{noise}^{2}$ sets the noise scale. Bulk eigenvalues are
pooled and above-edge modes retain their separation. The cleaned matrix is
mapped back to team coordinates and mixed equally with independent drift. The
first two members also use their original weekly team-result residual cleaner
with a unit-variance null.

Wigner's 1955 semicircle law came from nuclear-physics random matrices, but it
describes symmetric random matrices, not sample covariance matrices. The code
reports a Wigner radius as a spectral diagnostic and deliberately does not mix
it into the Marchenko-Pastur covariance cutoff. Marchenko and Pastur's sample
covariance result was published in 1967, not 1955.

The scoring cleaner classified all 63 identifiable modes as noise in the final
104-week window, with $\lambda_+=3.1758$. The result-based cleaner retained one
of its 32 team modes, with $\lambda_+=2.4255$. The cutoff is an asymptotic
reference for the residual spectrum. A mode above it is a candidate for
persistent structure, since NHL weeks need not be independent.

The CLI reports the final scoring-window diagnostics under `scoring_mp_*`
and the result-based diagnostics under `mp_*` and `wigner_radius`.

## Data pipeline

The downloader gathers completed regular-season and playoff games from the NHL
web schedule API. It then fetches league-wide per-game `summary`, `powerplay`,
`penaltykill`, `realtime`, goalie, and monthly skater reports from the NHL Stats
API. Reports are joined by official game ID and home/road orientation;
incomplete joins fail.

The compact CSV contains scores, shots, shot attempts, faceoffs, power-play
goals/opportunities, penalty-kill goals allowed/times shorthanded, and MoneyPuck
expected goals plus compact skater IDs, usage, and effectiveness. Older null SAT
totals are reconstructed exactly from shots, misses, and opponent blocks. Listed
shot ZIPs are aggregated in memory and discarded. Only two xG totals and a
coverage flag survive per game. See
[data/README.md](data/README.md) for attribution, terms, schema, and storage.
Actual starter and skater records are retained strictly as post-game history.

## Quick start

Python 3.11 or newer is required.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

nhl-predict download --seasons 20192020 20202021 20212022 20222023 20232024 20242025 20252026
nhl-predict backtest --evaluate-from 20212022
nhl-predict predict --date 2026-10-10
python -m pytest
```

Downloaded data is ignored by Git. The downloader stores one compact CSV rather
than raw API responses, and generated ledgers go under ignored `artifacts/`.
The complete seven-season development workspace is measured during validation
and remains several orders of magnitude below the hard 10 GB ceiling.
The download command prints the exact CSV byte size and SHA-256 digest so a
benchmark can be tied to the data bytes that produced it.

### Forecast an upcoming date

`nhl-predict predict` fits the ensemble to every completed row in
`data/games.csv`, downloads one exact NHL schedule date, and prints home-win
probabilities, member weights, team/player/chemistry/overall Elo, latent margin
uncertainty, and 95% epistemic bounds, then writes `artifacts/forecast.csv`. It
rejects any schedule at or
before the latest training result, preventing an accidental historical forecast
from using future games. An unpublished or game-free date returns an empty
prediction list without creating a misleading artifact.

The command predicts regular-season and playoff games only. New teams present
in a future schedule receive the same zero-centered prior as every other unseen
team. Forecasts currently use information through the latest completed game;
they do not pretend that unrecorded starting-goalie or lineup news is known.

## Verified benchmark

The same 8,761,262-byte [seven-season dataset](data/README.md) initialized both
models on 9,157 completed games and scored 6,993 from 2021–22 through 2025–26.
Settings were selected on the mean 2022–23 and 2023–24 log loss. The table uses
the same date-slate protocol for all comparisons.

| Model | Log loss | Brier | Accuracy | Correct picks |
|---|---:|---:|---:|---:|
| Two-member reference | 0.658174 | 0.233198 | 60.45% | 4,227 |
| Three-member ensemble | **0.658017** | **0.233106** | **60.53%** | **4,233** |

| Season | Games | Reference log loss | Ensemble log loss | Ensemble accuracy |
|---|---:|---:|---:|---:|
| 2021–22 | 1,401 | 0.642485 | 0.644031 | 64.10% |
| 2022–23 | 1,400 | 0.657132 | 0.655990 | 61.79% |
| 2023–24 | 1,400 | 0.653466 | 0.652885 | 61.71% |
| 2024–25 | 1,398 | 0.656321 | 0.657035 | 60.01% |
| 2025–26 | 1,394 | 0.681575 | 0.680249 | 55.02% |

The average log-loss change was −0.000157. A paired bootstrap resampling NHL
weeks within each season gave a 95% interval of [−0.001114, +0.000822]. The gain
is small relative to this uncertainty. Switching off late-tie strategy changed
win log loss from 0.65801708 to 0.65801701 and regulation-tie log loss from
0.52977617 to 0.52977752. Switching to independent scoring drift changed win log
loss to 0.65802202. These ablations show the size of each effect on this dataset.

```powershell
nhl-predict backtest --evaluate-from 20212022 --output artifacts/current.csv
nhl-predict backtest --evaluate-from 20212022 --legacy-model --output artifacts/legacy.csv
nhl-predict backtest --evaluate-from 20212022 --no-strategy --output artifacts/no-strategy.csv
nhl-predict backtest --evaluate-from 20212022 --no-spectral-drift --output artifacts/no-spectral-drift.csv
```

### 2026–27 holdout

The ensemble and reference settings were frozen before scoring the first 435
games of 2026–27, through November 30, 2026. Each model assimilated completed
slates during the holdout and retained its original settings.

| Model | Log loss | Brier | Accuracy | Correct picks |
|---|---:|---:|---:|---:|
| Two-member reference | 0.665953 | 0.236864 | 58.62% | 255 |
| Three-member ensemble | **0.664446** | **0.236093** | **59.08%** | **257** |

The holdout CSV SHA-256 is
`55e759f54205efab6fd3e1d895f693f4b42ea8bac1c758a02da9149beeb711f3`.
Append its rows to the frozen seven-season CSV, keeping just one header. The
merged input SHA-256 is
`ca61145a837d5dfc4e90f834140620b5fbccfb452b5ffdb1788b4b413bf2d110`.

```powershell
nhl-predict download --seasons 20262027 --through 2026-11-30 --output data/holdout-20262027.csv
python -c "from pathlib import Path; p = Path('data'); (p / 'evaluation-20262027.csv').write_bytes((p / 'games.csv').read_bytes() + (p / 'holdout-20262027.csv').read_bytes().split(b'\n', 1)[1])"
nhl-predict backtest --input data/evaluation-20262027.csv --evaluate-from 20262027 --output artifacts/holdout.csv
nhl-predict backtest --input data/evaluation-20262027.csv --evaluate-from 20262027 --legacy-model --output artifacts/holdout-legacy.csv
```

### Previous benchmark and model selection

The prior release used start-time ordering within a slate. Its benchmark trained on 9,157
games from 2019-20 through 2025-26 and scored the final 6,993 games. It used an
8,761,262-byte `data/games.csv` with SHA-256
`d12100f19744a742cc9ed7fdaf47559eb40635b728714079ecdd0fccf72bb80c` and
produced:

```json
{
  "accuracy": 0.6047476047476047,
  "brier_score": 0.23319281435657332,
  "elo_log_loss": 0.6748934351602023,
  "final_chemistry_pairs": 76173.0,
  "final_fast_james_stein_weight": 0.45,
  "final_player_elos": 1857.0,
  "final_possession_weight": 0.55,
  "final_probability_temperature": 1.1,
  "games": 6993.0,
  "home_rate_log_loss": 0.6906025254572833,
  "log_loss": 0.658162142200604,
  "mp_noise_eigenvalues": 31.0,
  "mp_signal_eigenvalues": 1.0
}
```

Season-level results expose drift hidden by the aggregate:

| Season role | Games | Model log loss | Elo log loss | Brier | Accuracy |
|---|---:|---:|---:|---:|---:|
| 2021-22 evaluation | 1,401 | 0.64247 | 0.65655 | 0.22549 | 63.88% |
| 2022-23 validation | 1,400 | 0.65714 | 0.67030 | 0.23269 | 61.07% |
| 2023-24 validation | 1,400 | 0.65344 | 0.67205 | 0.23094 | 61.79% |
| 2024-25 parameter holdout | 1,398 | 0.65632 | 0.67657 | 0.23250 | 60.37% |
| 2025-26 prospective check | 1,394 | 0.68155 | 0.69912 | 0.24440 | 55.24% |

Against the preceding published model, log loss falls from 0.658318 to 0.658162,
Brier score falls from 0.233230 to 0.233193, and accuracy rises from 60.22% to
60.47%: 18 additional correct winners. Four seasons improve log loss; 2025-26
instead improves winner accuracy by seven games while log loss worsens, a drift
tradeoff kept visible rather than hidden in the aggregate.

The defaults improve mean log loss across the 2022-23 and 2023-24 validation
seasons while retaining the later seasons as explicit robustness checks.
The explored grid covered team prior variance 0.05-3.0, context
variance 0.1-3.0, daily diffusion $10^{-8}$-$10^{-3}$, form decay
0.30-0.985, offseason retention 0.3-1.0, and offseason variance 0.005-0.4.
Later seasons were retained as explicit robustness checks rather than folded
into one randomly shuffled training score.

Shot-quality feature selection used the same validation seasons. Eight fixed
ablations compared the previous score/shot percentages with xG share and xG
residuals. The retained six-feature set improved validation mean log loss from
0.658493 to 0.658196. It also improves the five-season aggregate modestly; raw
goal share and actual shooting/save percentages were removed as redundant,
noisier versions of the xG decomposition.

An overtime power-likelihood grid (0.40, 0.55, 0.70, 0.85, 1.00) selected 0.70,
improving validation mean log loss from 0.658196 to 0.657943. The later 2024-25
check also improved; 2025-26 was essentially flat and slightly worse.

The advanced-model experiments used the 2022-23 and 2023-24 mean as the primary
selection score and reported the next two seasons separately:

| Candidate | Validation mean log loss | Later-season mean | All games | Decision |
|---|---:|---:|---:|---|
| Previous model average | 0.657417 | 0.671099 | 0.663269 | Reference |
| Revised horizons and shrinkage | 0.657275 | 0.670532 | 0.662982 | Retain |
| Stronger prior + lower drift | 0.657031 | 0.670378 | 0.661729 | Retain |
| Back-to-back status | 0.656207 | 0.669811 | 0.660636 | Retain |
| Five-day congestion | 0.655876 | 0.668870 | 0.660110 | Retain |
| Previous ensemble retuning | 0.655805 | 0.668858 | 0.660047 | Retain |
| Arizona/Utah continuity | 0.655792 | 0.668756 | 0.660000 | Retain |
| Fixed 54/46 robust blend | 0.655770 | 0.668753 | 0.659962 | Retain |
| Margin/shrinkage retuning | 0.655722 | 0.668655 | 0.659890 | Retain |
| Two-season warm-up + 55/45 blend | **0.655477** | **0.668463** | **0.658318** | Retain |
| Corrected SAT, team only | 0.655319 | 0.668873 | **0.658055** | Retain |
| + player Elo | 0.655297 | 0.668936 | 0.658165 | Retain for +11 winners |
| + pair chemistry | 0.655293 | 0.668935 | 0.658162 | Retain for +1 winner |
| + matchup residual | **0.655292** | 0.668935 | 0.658162 | Retain for proper scores |

An intercept and separate online logit calibrator, faceoff and starter-save
form, separate fatigue coefficients,
seasonal home-ice resets, dynamic model weights, schedule-sequence corrections,
and extra model-average members did not pass that release's validation and
later-season gate.

The full player/matchup layer adds 12 winners over the corrected-SAT team-only
ablation: four seasons improve and 2025-26 ties. It
beats Elo on log loss in every season. The ablation table also shows the cost:
team-only probabilities have lower aggregate log loss, while the requested
player, chemistry, and matchup layer supplies the stronger winner classification.

## Reproducibility and limitations

- Schedules/results come from `api-web.nhle.com`; per-game reports come from
  `api.nhle.com/stats/rest`. The public schemas are not versioned, so validation
  fails instead of silently imputing missing values.
- Hyperparameters are fixed defaults in `BayesianPlackettLuce` and
  `BayesianModelAverage`; the benchmark command requires no hidden notebook or
  private configuration.
- Current rolling features include xG, shots, SAT, schedule fatigue, special
  teams, player Elo, pair chemistry, and matchup residuals.
  A time-zone travel feature was researched but rejected: it worsened validation
  mean log loss from 0.658196 to 0.658442, and a strongly shrunk travel prior did
  not beat exclusion. A future candidate needs actual distance and circadian
  direction. A prior-start goalie mixture was also rejected: validation log
  loss worsened from 0.657943 to 0.658201, while a strongly shrunk goalie prior
  only approached exclusion (0.657946). The current model therefore uses the
  last observed lineup and starter. Confirmed pregame starters, scratches,
  injuries, line combinations, and market odds require timestamped historical
  snapshots; final rosters or later revisions leak.
- "Most accurate" remains a benchmark target. Every model change is checked on
  fixed later seasons, and any tradeoff is reported rather than hidden.

## Research basis

- [Guiver & Snelson (2009), *Bayesian inference for Plackett-Luce ranking
  models*](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/plackett.pdf):
  Bayesian regularization and uncertainty for sparse rankings.
- [Plackett (1975), *The Analysis of
  Permutations*](https://doi.org/10.2307/2346567): the ranking likelihood.
- [James & Stein (1961), *Estimation with quadratic
  loss*](https://digicoll.lib.berkeley.edu/record/112898): the multivariate
  normal shrinkage result and its dimension-three boundary.
- [Davidson (1970), *On Extending the Bradley-Terry Model to Accommodate Ties
  in Paired Comparison Experiments*](https://doi.org/10.1080/01621459.1970.10481082):
  motivates treating overtime results as near-ties for rating updates.
- [Marchenko & Pastur (1967), *Distribution of eigenvalues for some sets of
  random matrices*](https://doi.org/10.1070/SM1967v001n04ABEH001994): the
  sample-covariance noise spectrum.
- [Wigner (1955), *Characteristic vectors of bordered matrices with infinite
  dimensions*](https://doi.org/10.2307/1970079): the nuclear-physics
  random-matrix lineage and semicircle law.
- [Macdonald (2012), *Evaluating NHL Goalies, Skaters, and Teams Using Weighted
  Shots*](https://arxiv.org/abs/1205.1746): shot quality, goaltending, and team
  evaluation motivate the rolling shot/finishing/save decomposition.
- [MoneyPuck Download Data](https://moneypuck.com/data.htm): published shot
  probabilities used under its attributed non-commercial data terms.
- [Charest et al. (2022), *Associations between time zone changes, travel
  distance and performance*](https://doi.org/10.1016/j.jsams.2022.10.005):
  motivates the audited travel candidate and its acclimation assumption.
- Forward validation preserves temporal order by forecasting a full NHL date
  before updating any posteriors or form statistics from that slate.
