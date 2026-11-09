# Can machine learning pick the better trades?

Experiment report: development period (September 2020 to December 2024) and one-time holdout test (January 2025 to October 2026) · November 9, 2026

This report explains what was tested, how, and what came out, in plain language. Every number comes from the saved runs listed at the end, and every chart can be rebuilt with `uv run python scripts/make_report_figures.py`. Sections 1 to 6 cover the development experiments; section 7 the configuration that was frozen and pre-registered from them; section 8 the single test on data that had never been touched.

## The short version

- **On the untouched holdout period, the result is null.** The pre-registered filter improved the average trade for all three strategies, including the one never used during development (+0.067 R for Donchian, +0.035 R for Bollinger + RSI, +0.042 R for the EMA crossover), but none of those improvements is distinguishable from zero, so the pre-registered success criteria are not met. The direction matches the development results; the size is about half, and the sample is too small to confirm it.
- **The two trading rules lose money as they stand.** Before costs, they are about breakeven (Donchian) or slightly negative (Bollinger + RSI). Trading costs then take about 0.09 R per trade, which turns both into steady losers.
- **A machine-learning filter can tell slightly better trades from slightly worse ones.** The best filters improve the average trade by about 0.03 to 0.06 R (where 1 R is the amount risked on a trade). The improvement beats almost every random filter of the same size, survives double trading costs, and shows up on every combinatorial backtest path.
- **The improvement is small and does not reliably rescue the strategies.** Keeping only the better-ranked trades, both strategies still lose money. Sizing positions by the model's confidence brought the Donchian breakout to roughly breakeven (+0.02 R per unit risked, with an interval that includes zero), but that was the best of nine settings, it uses only about 7% of the original risk, and it does not pass the test that corrects for how many configurations were tried. The models rank trades only a little better than a coin flip (AUC 0.51 to 0.54).
- **Several "obvious" improvements did not help.** More hyperparameter tuning, more feature groups and one shared model for both strategies added no reliable gain, and isotonic calibration made the probabilities worse. Those are useful findings in their own right.
- **The evidence is stronger for the Donchian breakout than for the Bollinger + RSI fade.** For Bollinger + RSI, the shuffled-label control scores about as well as the real model on ranking, and several results there sit right at the edge of significance.

## 1. The question

A trading rule (a "primary strategy") fires a signal: buy here, or sell here. Some of those signals turn into winning trades and some into losing ones. *Meta-labeling* asks a second question on top: at the moment the rule fires, using only what is known at that moment, can a model predict whether **this particular** trade will win after costs? If it can, you could skip the trades it expects to lose and keep the rest.

The test is strict. A useful filter has to beat three things:

1. **Taking every trade** (the rule on its own).
2. **A random filter** that keeps the same number of trades, chosen by chance. Any filter that keeps fewer trades will look different from the rule just by luck, so the real filter has to beat the luck.
3. **A simple hand-written rule**: only trade when the trend-strength indicator ADX is above 20.

## 2. The setup

**Markets.** Five large cryptocurrencies against the US dollar stablecoin USDT: Bitcoin, Ethereum, BNB, XRP and Solana, using one-hour price bars from Binance. Crypto trades around the clock and has many signals, which gives enough trades to study.

**Trading rules.** Two rules are used for development. A third is kept locked away for the final test.

| Rule | In plain words | Role |
| --- | --- | --- |
| Donchian breakout | Buy when the price closes above its highest point of the last 55 hours; sell short when it closes below its lowest point | Development |
| Bollinger + RSI fade | Buy when the price falls below its normal range and looks oversold; sell short in the mirror case | Development |
| EMA crossover | Buy when a fast moving average crosses above a slow one; sell short in the mirror case | Held out until the final test |

The rules use standard textbook settings that were fixed in advance and never tuned on this data.

**How a trade is scored.** Every trade enters at the next hour's opening price. It has a profit target and a stop-loss, each 1.5 times the recent average hourly price range (ATR) away from the entry price, and a time limit of 48 hours. Trading costs are 0.14% per round trip (0.05% fee plus 0.02% slippage, each way). A trade is labeled a **win** if it makes money after costs.

Results are measured in **R**: profit or loss divided by the amount risked (the distance to the stop). A trade that hits its stop loses about 1 R; a trade that hits its target gains about 1 R. The main score is **expectancy**: the average R per trade.

**What the model sees.** 44 measurements of the market at the moment the signal fires, in ten groups: recent returns, volatility, trend versus noise, classic indicators (RSI, MACD and others), trading volume and order flow, how strong the signal itself was, how the strategy's recent trades went, time of day and week, trade direction, and Bitcoin's own state as a market backdrop. Every measurement uses only data available at that moment, and tests in the code check this by changing the future and confirming nothing in the past moves.

**Models compared.** A "base rate" model that always predicts the average win rate, L1-regularized logistic regression, random forest, LightGBM (gradient-boosted trees) and a small neural network.

## 3. How the testing works

Financial data has traps that ordinary machine-learning tests fall into. Trades overlap in time, markets change, and with enough tries something always looks good by chance. The design guards against each of these.

- **Train on the past, test on the future (walk-forward).** Every three months, the model is retrained on trades that had fully finished more than 48 hours earlier, then used to judge the next three months of signals. The judged period runs from October 2021 to December 2024: 4,600 Donchian trades and 3,172 Bollinger + RSI trades, each judged by a model that had never seen it.
- **No peeking across the boundary (purging and embargo).** A trade that was still open when the test period started is removed from training, so its outcome cannot leak in.
- **Settings are chosen early.** Hyperparameters are tuned only on trades that finished before the first test period began.
- **Probabilities become decisions.** The model's predicted chance of a win is calibrated on the most recent 20% of the training window. The filter then keeps a set share of signals (by default, the top half).
- **Controls that must fail.** Two sanity checks are run alongside every model. *Shuffled labels*: the same model is trained on win/loss labels that have been randomly shuffled, which should leave it with no skill. *Stale features*: the same model is fed measurements that are one hour old, which should leave it no better, or a little worse.
- **Honest uncertainty.** Every improvement comes with a 95% interval from a *block bootstrap*: the test period is resampled in chunks of days, which respects the fact that nearby trades share the same market conditions.
- **Correcting for many tries.** The *deflated Sharpe ratio* asks whether a result would still look good after accounting for how many configurations were tried. The *probability of backtest overfitting* (PBO) asks how often the configuration that looks best on one part of the data does worse than average on another part.

**What would count as success** (fixed before any results were seen):

| Criterion | Meaning |
| --- | --- |
| Expectancy lift | The 95% interval for the improvement in average R per trade lies above zero |
| Beats random | The filter beats at least 95% of random filters of the same size |
| Drawdown | The worst losing stretch is no more than 25% deeper than without the filter |
| Holds at 2x costs | The improvement survives if trading costs double |
| CPCV paths | The improvement shows up on at least two thirds of combinatorial backtest paths |
| Calibrated | Predicted win chances are within 5 percentage points of actual win rates on average |

## 4. Starting point: the rules without any filter

![Average R per trade before and after costs](figures/fig1_baseline_costs.png)

| Rule | Trades (whole dev period) | Win rate | Before costs | Costs | After costs |
| --- | --- | --- | --- | --- | --- |
| Donchian breakout | 6,384 | 49.7% | −0.006 R | 0.090 R | −0.096 R |
| Bollinger + RSI fade | 4,290 | 46.8% | −0.065 R | 0.094 R | −0.159 R |

The Donchian breakout is essentially breakeven before costs; the Bollinger + RSI fade already loses a little. A round trip costs about a tenth of the amount risked, because the stops on hourly bars are close to the entry price. Any useful filter therefore has to find trades good enough to clear that cost.

## 5. Results, experiment by experiment

### E1: Is there anything to learn, and which kind of model finds it?

**What was compared.** All five models on the same features, the same tests and the same decision rule (keep the top half of signals).

![Improvement in average R per trade for each model](figures/fig2_e1_lift.png)

| Model | Donchian: change in R per trade (95% interval) | Bollinger + RSI: change in R per trade (95% interval) | Share of signals kept |
| --- | --- | --- | --- |
| Base rate | 0.000 (takes every trade) | 0.000 (takes every trade) | 100% |
| L1 logistic | 0.000 (takes every trade) | 0.000 (takes every trade) | 100% |
| Random forest | **+0.053** (+0.031 to +0.080) | **+0.043** (+0.012 to +0.077) | 62–64% |
| LightGBM | **+0.030** (+0.013 to +0.047) | +0.027 (−0.000 to +0.058) | 68–69% |
| Small neural network | **+0.047** (+0.024 to +0.072) | +0.014 (−0.006 to +0.036) | 71–75% |

- **The linear model found nothing.** After tuning, the L1 penalty shrank every coefficient to zero, so it predicted the same chance for every trade and the filter kept them all. A linear combination of these features carries no usable signal.
- **The tree models and the neural network found a small, real effect.** The random forest did best on both strategies, with intervals clearly above zero.
- **The filters beat random choice.** Picking the same number of trades at random, 2,000 times, never matched the random forest's selection:

![Random filters versus the model's filter](figures/fig5_e1_random_filters.png)

- **But the strategies still lose.** Filtering cuts the cumulative losses by roughly 40% to 70%, partly because fewer trades are taken and partly because the trades taken are better on average. Neither strategy becomes profitable:

![Cumulative R with and without the filter](figures/fig4_e1_equity.png)

- **The ranking skill is small, and only clearly real for Donchian.** AUC measures how well a model ranks winners above losers (0.5 is a coin flip). For Donchian, the real models score 0.527 to 0.534 and both controls score lower. For Bollinger + RSI, the shuffled-label control reaches 0.515 to 0.531, about as high as the real models. That control is not leaking: retraining every quarter on recent outcomes lets even a skill-less model track whether the strategy has lately been winning more or less, and that drifts slowly. But it means the Bollinger + RSI ranking result cannot be separated from that effect.

![AUC of real models versus controls](figures/fig3_e1_auc_controls.png)

- **The predicted probabilities are too confident.** The model's predicted win chances are spread wider than real outcomes justify, and on log loss (a score for probability quality) no calibrated model beat simply predicting the average win rate (0.693). E4 traces this to the isotonic calibration step used here.

![Predicted versus actual win rate](figures/fig6_e1_calibration.png)

- **What the model looks at.** For Donchian breakouts, the most influential measurement is how unusual the trading volume was when the breakout happened, followed by the last four hours' return, MACD and the efficiency ratio (how straight the recent price path was). For the Bollinger + RSI fade, the efficiency ratio leads, followed by how the strategy's last 20 trades went and volume. These make intuitive sense: breakouts on heavy volume and fades in choppy (not trending) markets are classic trader rules of thumb.

![Most influential features](figures/fig7_e1_shap.png)

**Is the improvement just avoiding costs?** Costs are measured in R, so a trade with a wider stop pays less cost per R. A filter could look better simply by preferring wider-stop trades, without predicting anything. Splitting the improvement shows this is not what happened: almost all of it is there before costs.

| Strategy | Model | Improvement after costs | Before costs | From cheaper trades | Win rate: kept vs all |
| --- | --- | --- | --- | --- | --- |
| Donchian | Random forest | +0.053 R | +0.052 R | +0.001 R | 52.2% vs 49.7% |
| Donchian | LightGBM | +0.030 R | +0.028 R | +0.002 R | 51.1% vs 49.7% |
| Bollinger + RSI | Random forest | +0.043 R | +0.042 R | +0.001 R | 49.1% vs 47.0% |
| Bollinger + RSI | LightGBM | +0.027 R | +0.024 R | +0.003 R | 48.3% vs 47.0% |

**Which model goes forward.** The rule, written down before the results, was: carry forward the model with the best out-of-sample log loss, and if none beats the base rate, carry LightGBM. None beat the base rate, so experiments E2 to E5 use LightGBM, even though the random forest did better on trading results here. That is worth revisiting for the final configuration.

**Against the pre-set success criteria**, the random forest passed all six for both strategies; LightGBM and the neural network passed all six for Donchian. For Bollinger + RSI, LightGBM missed the expectancy-lift criterion (its interval touches zero), and the neural network missed both that and the random-filter criterion (it beat 90.6% of random filters, short of 95%). The base rate and the linear model fail, as expected for filters that keep every trade. The probability of backtest overfitting across the five models is close to zero (0.000 and 0.002): the nonlinear models beat the do-nothing ones consistently across the data.

### E2: Which information matters?

**What was compared.** LightGBM with feature groups added one step at a time.

![Improvement as feature groups are added](figures/fig8_e2_feature_groups.png)

- **Classic indicators alone are not enough.** RSI, MACD, Bollinger position and the stochastic oscillator gave no reliable improvement for either strategy.
- **Volatility and trend-versus-noise measurements carry most of the value.** Adding them produced the first clear improvement for both strategies (+0.031 R Donchian, +0.047 R Bollinger + RSI).
- **Adding more after that did not reliably help.** Volume, strategy state and the remaining groups moved the results around within each other's uncertainty, and using all 44 features was no better than the smaller sets.
- **Picking a "best" step here would be overfitting.** The probability of backtest overfitting across these five feature sets is 0.34 for Donchian and 0.17 for Bollinger + RSI: the set that looks best is fairly likely to be the luck of this particular sample.

### E3: One model per strategy, or one shared model?

**What was compared.** Separate LightGBM models for each strategy against a single model trained on both, with a flag telling it which strategy fired.

![Separate models versus one shared model](figures/fig9_e3_scope.png)

On all trades together the two approaches look the same (+0.027 R pooled versus +0.030 and +0.027 R separate). Split by strategy, they are not: the shared model does a little better for Donchian (+0.041 R) and loses the improvement for Bollinger + RSI entirely (+0.003 R). Donchian has more trades, so the shared model learns mostly Donchian's patterns. This supports the starting assumption that each strategy needs its own model.

### E4: How should a probability become a trade decision?

**What was compared.** Three ways to adjust the model's probabilities (none, Platt scaling, isotonic regression) crossed with three ways to act on them: take every trade with at least a 50% predicted chance; take the top half of signals; or take every trade above 50% and size it by confidence, from nothing at 50% up to a full position at 65%. For the sizing rule, results are measured per unit of risk actually taken, so a smaller position counts for less.

![Improvement by calibration and decision rule](figures/fig10_e4_decision_rules.png)

- **Isotonic calibration was making things worse.** Without any adjustment, LightGBM's own probabilities score a log loss of 0.691, a hair better than predicting the average (0.693). Platt scaling keeps that (0.692). Isotonic calibration, which E1 to E3 used, worsens it to 0.711: with only the most recent 20% of training trades to learn from, the flexible isotonic curve fits noise. This explains E1's overconfident probabilities.
- **Being choosier helps per trade.** Taking only trades the model gives at least a 50% chance keeps about 35% to 40% of Donchian signals and improves the average trade more (+0.06 to +0.09 R) than keeping the top half (+0.03 to +0.06 R).
- **Sizing by confidence helps most for Donchian.** With Platt scaling and confidence-based sizing, the Donchian filter improves the average trade by **+0.129 R** (95% interval +0.077 to +0.178). Per unit of risk taken, the filtered strategy is roughly breakeven (+0.021 R), against −0.108 R unfiltered, and its Sharpe ratio moves from −3.0 to +0.27.
- **Three cautions on that best result.** First, it trades small: positions are typically 8% to 26% of full size, so it puts only about 7% of the unfiltered strategy's risk to work. Second, adding the improvement's interval to the unfiltered −0.108 R gives an absolute range of about −0.03 to +0.07 R per unit of risk, which includes zero: it is "about breakeven", not "profitable". Third, it is the best of nine settings found after four earlier experiments; the deflated Sharpe ratio, which accounts for the roughly 1,800 tuning trials behind this experiment, is 0, meaning a Sharpe of 0.27 is well within what luck alone would produce.
- **For Bollinger + RSI, almost nothing is clearly above zero.** Only the strictest setting (no calibration, keep trades above 50%) passes, and it keeps just 19% of signals, so it rests on few trades.
- **Choosing among these nine settings is not mostly luck.** The probability of backtest overfitting across them is 0.01 for Donchian and 0.00 for Bollinger + RSI. They share one model's predictions and differ only in how the predictions are used, so their ordering is stable from one part of the data to another.

| Calibration + decision | Donchian: change in R (95% interval) | Signals kept | Bollinger + RSI: change in R (95% interval) | Signals kept |
| --- | --- | --- | --- | --- |
| none + p ≥ 0.5 | +0.059 (+0.021 to +0.096) | 38% | +0.092 (+0.015 to +0.176) | 19% |
| none + top half | +0.060 (+0.037 to +0.087) | 56% | +0.038 (−0.003 to +0.078) | 54% |
| none + size by p | +0.094 (+0.030 to +0.154) | 38% | +0.109 (−0.033 to +0.246) | 19% |
| Platt + p ≥ 0.5 | +0.086 (+0.045 to +0.125) | 35% | +0.045 (−0.006 to +0.095) | 44% |
| Platt + top half | +0.060 (+0.037 to +0.087) | 56% | +0.029 (−0.011 to +0.071) | 53% |
| **Platt + size by p** | **+0.129 (+0.077 to +0.178)** | 35% | +0.057 (−0.033 to +0.144) | 44% |
| isotonic + p ≥ 0.5 | +0.063 (+0.028 to +0.101) | 39% | +0.032 (−0.013 to +0.082) | 48% |
| isotonic + top half | +0.030 (+0.013 to +0.047) | 69% | +0.027 (−0.000 to +0.058) | 68% |
| isotonic + size by p | +0.123 (+0.070 to +0.173) | 39% | +0.062 (−0.002 to +0.125) | 48% |

A note on how this section was produced: the first E4 run averaged "position size × R" over trades without dividing by total size. Shrinking every position toward zero then pulled a negative average toward zero and looked like skill. The bug was found while reading these results, fixed (`d34d9d0`, with a test that downsizing every position leaves the numbers unchanged), and E4 was rerun. The other experiments take every chosen trade at full size, so their numbers were unaffected.

### E5: How much does tuning help, and how much does it overfit?

**What was compared.** Tuning LightGBM for 25, 100 or 300 trials, aiming either at log loss (probability quality) or at precision (the win rate of the top half of signals).

![Improvement by tuning budget and objective](figures/fig11_e5_tuning_budget.png)

- **More tuning did not buy more improvement.** With log loss as the target, 25 trials did slightly better than 100 or 300 for both strategies.
- **The tuning search overfits.** The table below compares the score tuning *thought* it would get (on its own validation folds) with the score it actually got on new data. For Bollinger + RSI, more trials made the inner score better and the real score worse: the search learned the quirks of its validation folds.

| Strategy | Tuned for | Trials | Score during tuning | Score on new data |
| --- | --- | --- | --- | --- |
| Donchian | log loss (lower is better) | 25 / 100 / 300 | 0.6917 / 0.6915 / 0.6913 | 0.6910 / 0.6915 / 0.6914 |
| Bollinger + RSI | log loss (lower is better) | 25 / 100 / 300 | 0.6898 / 0.6884 / 0.6869 | 0.6935 / 0.6931 / 0.6940 |
| Donchian | precision (higher is better) | 25 / 100 / 300 | 0.530 / 0.530 / 0.530 | 0.518 / 0.522 / 0.520 |
| Bollinger + RSI | precision (higher is better) | 25 / 100 / 300 | 0.502 / 0.514 / 0.514 | 0.502 / 0.512 / 0.512 |

- **Aiming at precision helped Donchian a little** (up to +0.072 R at 300 trials) but not Bollinger + RSI, and the probability of backtest overfitting across these six settings is 0.56 for Bollinger + RSI: for that strategy, which tuning setting "wins" is close to a coin flip.
- Note how close every log loss is to 0.693, the score of always predicting the average. The models are only slightly better than guessing, which is consistent with everything above.

## 6. What it all means

**What is supported by the evidence.**

1. There is a small, real, learnable signal in whether these trades will win, mostly in how volatile and how trending the market is when the signal fires, and in whether volume confirms a breakout. It is clearest for the Donchian breakout.
2. Nonlinear models (random forest, LightGBM, neural network) find it; a linear model does not.
3. The improvement is about 0.03 to 0.06 R per trade when keeping the better-ranked trades (up to about 0.13 R for Donchian when also sizing by confidence), beats random filters of the same size, survives double costs, and is not an artifact of cheaper trades.

**What is not supported.**

1. That the filter makes these strategies profitable. Keeping the better-ranked trades never did. Sizing by confidence brought Donchian to about breakeven, with an interval that includes zero, a small amount of risk deployed, and no significance after correcting for the number of trials (see E4).
2. That the models' probabilities carry much information. At best (uncalibrated or Platt-scaled LightGBM), their log loss is 0.691 against 0.693 for predicting the average.
3. That more tuning, more features, or a pooled model would help. Each was tested and none added a reliable gain.
4. That anything here is more than a weak effect for the Bollinger + RSI fade. Its shuffled-label control ranks trades about as well as the real model, and most of its improvements have intervals touching zero.

**Limits to keep in mind.**

- **This is the development period, used for every experiment.** E1 to E5 all looked at the same three years. Choosing settings after seeing five experiments' results is itself a mild form of overfitting, which is exactly why the final configuration was then tested once on the untouched holdout period (section 8), where the improvement came out at about half its development size.
- **Backtest only.** No live trading, assumed costs, no market-impact or capacity analysis, crypto only.
- **The positive control worked.** On a synthetic market with a known, planted pattern, the same pipeline found the pattern and named the right features; on a synthetic market with no pattern, it found nothing. So the small effect here is a property of the data, not of the machinery.

## 7. The final configuration, frozen before the holdout

One configuration was chosen from the evidence above, written into `configs/experiments/final.yaml` and `preregistration.md`, and committed (commit `5f6c310`, November 9, 2026, 18:00 IST) **before** any holdout data was loaded. The code refuses to load holdout data until such a commit exists, so the commit time is the proof that nothing was tuned on the holdout.

| Choice | Setting | Why |
| --- | --- | --- |
| Model | LightGBM | Chosen by the rule fixed before E1; all later experiments were built on it. (The random forest did better in E1; it was considered and not chosen.) |
| Features | All 44 | No smaller set was reliably better (E2), and picking one would risk overfitting (PBO up to 0.34). |
| Scope | One model per strategy | A shared model favored Donchian and lost the effect for Bollinger + RSI (E3). |
| Calibration | Platt scaling | Keeps probability quality; isotonic overfits (E4). |
| Decision | Size by confidence (0 at p = 0.5, full at p = 0.65) | Largest and most stable improvement for Donchian (E4), with low overfitting risk among decision rules (PBO 0.01). |
| Tuning | Log loss, 100 trials, on the whole development period | More trials did not help and overfit the tuning folds (E5). |

**The pre-registered bar for success:** for at least one development strategy, the improvement's 95% interval lies above zero, it beats 95% of random filters, the drawdown is no worse than 25% beyond unfiltered, it survives double costs and it is well calibrated, **and** the improvement is above zero for the never-used EMA crossover. The expectation written down in advance was "a small improvement, clearer for Donchian than for Bollinger + RSI, probably not enough to make any strategy reliably profitable".

## 8. The holdout test

**What was run.** The frozen configuration, once, on January 2025 to October 2026: 22 months none of the development work had seen, on all five coins, for the two development strategies and for the EMA crossover, which was never used for any design or tuning decision. The model was retrained every quarter on all trades that had finished before each retraining date, just as it would be used in practice. The run took three minutes, loaded holdout data exactly once, and was not repeated.

![Holdout improvement for each strategy, with the development estimate](figures/fig12_final_lift.png)

| | Donchian breakout | Bollinger + RSI fade | EMA crossover (held out) |
| --- | --- | --- | --- |
| Holdout signals | 2,872 | 1,817 | 1,615 |
| Signals the filter traded | 902 (31%) | 417 (23%) | 837 (52%) |
| Average R per trade, unfiltered | −0.127 | −0.165 | −0.165 |
| Average R per unit of risk, filtered | −0.060 | −0.130 | −0.123 |
| **Change (95% interval)** | **+0.067 (−0.014 to +0.146)** | **+0.035 (−0.068 to +0.174)** | **+0.042 (−0.031 to +0.142)** |
| Development estimate of the same change | +0.129 | +0.057 | (not used in development) |
| Beats random filters | 99.6% | 81.6% | 94.8% |
| Change at double costs | +0.069 | +0.048 | +0.065 |
| AUC: real / shuffled labels / stale features | 0.524 / 0.501 / 0.519 | 0.521 / 0.483 / 0.518 | 0.502 / 0.492 / 0.493 |
| Calibration error | 0.014 | 0.011 | 0.022 |
| Deflated Sharpe ratio | 0.14 | 0.06 | 0.00 |

**The verdict against the pre-registered criteria:**

| Criterion | Donchian | Bollinger + RSI | EMA crossover |
| --- | --- | --- | --- |
| Improvement's interval above zero | **fail** | **fail** | **fail** |
| Beats 95% of random filters | pass | **fail** | **fail** (94.8%) |
| Drawdown no worse than 25% beyond unfiltered | pass | pass | pass |
| Survives double costs | pass | pass | pass |
| Improvement on two thirds of CPCV paths (development period) | pass | pass | pass |
| Calibration error at most 0.05 | pass | pass | pass |

The first criterion fails for every strategy, so the pre-registered definition of success is not met. **This is a null result.**

**What the numbers say, in plain words.**

- **The direction held up; the size did not.** All three strategies' trades were better on average with the filter than without it, including the EMA crossover that the model had never been designed around. But each improvement is small next to the uncertainty, and the intervals all reach below zero. The Donchian improvement is about half its development estimate (+0.067 against +0.129 R). Shrinking by about half on new data is typical when the best of several settings is chosen on the same data it is judged on.
- **The filter beat random choice for Donchian, but not for the other two.** Donchian's filter beat 99.6% of random filters keeping the same share of trades. Bollinger + RSI's beat 81.6%, and the EMA crossover's 94.8%, just short of the 95% bar.

![Holdout filter against random filters](figures/fig14_final_random_filters.png)

- **The strategies still lose money.** Per unit of risk, the filtered Donchian strategy lost 0.060 R per trade against 0.127 R unfiltered. The chart below scales the filter up to the same total risk as taking every trade, to compare like with like. That scaling also magnifies the filter's few large positions, which is why its line is much bumpier (the sharp swings for Bollinger + RSI around January 2026 come from a handful of trades).

![Holdout cumulative R at equal total risk](figures/fig13_final_equity.png)

- **Little risk was put to work.** The confidence-based sizing traded small: overall it used only 6%, 4% and 8% of the risk of taking every trade at full size. That is why the drawdowns look tiny, and also why the sample behind each estimate is effectively smaller than the trade counts suggest.
- **The model's ranking skill was barely above chance, and zero for the new strategy.** AUC was 0.52 for the two development strategies and 0.50 (a coin flip) for the EMA crossover. The shuffled-label control fell to about 0.48 to 0.50, as it should; stale features scored about the same as fresh ones (0.52), consistent with the slowly changing market conditions the model relies on.
- **The probabilities were honest but uninformative.** Calibration error was small (0.01 to 0.02): on average, the predicted win chances were within 1 to 2 percentage points of what actually happened. But its log loss equaled that of always predicting the average (0.693 to 0.696), so its probabilities barely moved away from the average.

**What it means.** The holdout neither confirms nor clearly refutes the development finding. The filter pointed the right way three times out of three, which is mildly encouraging, but the effect is too small to show up reliably in 22 months of data with this little risk deployed, and nothing here suggests the filter makes these strategies worth trading. Read together with the development results, the most defensible conclusion is: **there may be a small, real signal in the market conditions around these signals, but it is too weak to rescue rules that lose to costs, and this study cannot confirm it out of sample.** That is a legitimate finding: a documented null result with working controls is more useful than an unverifiable success.

**What could be tested next (not pre-registered, so not part of this verdict):** pooling the holdout evidence across the three strategies, which all moved the same way, would give a larger sample (it was not specified in advance, so any such test would be exploratory); full-size rather than confidence-based positions, which would put more risk to work and narrow the intervals; strategies that are profitable before costs, where a filter has an edge to protect rather than a loss to shrink; and a longer holdout.

## Appendix: runs and reproduction

| Experiment | Run folder (under `reports/experiments/`) | Code version |
| --- | --- | --- |
| E1 model family | `e1_model_family/20261109T104658Z/` | `f0fb23c` |
| E2 feature groups | `e2_feature_groups/20261109T105343Z/` | `34bdb0e` |
| E3 training scope | `e3_training_scope/20261109T105550Z/` | `66376f0` |
| E4 decision rule | `e4_decision_rule/20261109T111411Z/` | `d34d9d0` (rerun after the sizing fix) |
| E5 tuning budget | `e5_tuning_budget/20261109T110609Z/` | `66376f0` |
| Final holdout run (once) | `final/20261109T123401Z/` | `5f6c310` (the pre-registration commit) |

Full result tables for every experiment are in `reports/results/`, and the pre-registration is `preregistration.md`. The final run's record (`context.json`) shows one holdout data access, made with the pre-registration committed and a clean working tree. To reproduce: `make data events label baseline dataset`, then `make experiments`, then `make final`, then `uv run python scripts/make_report_figures.py`. Experiment runs are also logged in the local MLflow store (`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`).

**Glossary.** *R*: profit or loss divided by the amount risked. *Expectancy*: average R per trade. *AUC*: how often the model ranks a random winner above a random loser (0.5 is chance). *Log loss*: a score for how good predicted probabilities are (lower is better; 0.693 is what you get by always predicting about 50%). *Coverage*: the share of signals the filter keeps. *Walk-forward*: repeatedly training on the past and testing on the next period. *Purging and embargo*: removing training trades whose outcomes overlap the test period. *Block bootstrap*: estimating uncertainty by resampling chunks of days. *Deflated Sharpe ratio*: a Sharpe ratio adjusted for how many configurations were tried. *PBO*: the probability that the best-looking configuration is worse than average on new data.
