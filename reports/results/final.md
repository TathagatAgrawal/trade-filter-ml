# final

Frozen recipe from E1-E5 (LightGBM, all 44 features, one model per strategy, Platt calibration, confidence-based sizing, log-loss tuning with 100 trials), walked forward quarterly through the holdout (Jan 2025 - Oct 2026) for the two development strategies and the held-out EMA crossover. Run once.

Expectancy in R per trade; differences are ML minus unfiltered with stationary-bootstrap intervals; random percentile places the ML filter in the distribution of random filters at equal coverage; controls (permutation, feature shift) should show AUC near 0.5 or a drop.

## Results

|                         |   ('donchian', 'final') |   ('bb_rsi', 'final') |   ('ema_cross', 'final') |
|:------------------------|------------------------:|----------------------:|-------------------------:|
| coverage                |                   0.314 |                 0.229 |                    0.518 |
| unfiltered_expectancy_r |                  -0.127 |                -0.165 |                   -0.165 |
| ml_expectancy_r         |                  -0.060 |                -0.130 |                   -0.123 |
| expectancy_diff         |                   0.067 |                 0.035 |                    0.042 |
| expectancy_diff_low     |                  -0.014 |                -0.068 |                   -0.031 |
| expectancy_diff_high    |                   0.146 |                 0.174 |                    0.142 |
| random_percentile       |                  99.600 |                81.600 |                   94.800 |
| rule_expectancy_r       |                  -0.116 |                -0.161 |                   -0.160 |
| expectancy_diff_2x      |                   0.069 |                 0.048 |                    0.065 |
| unfiltered_sharpe       |                  -3.366 |                -3.359 |                   -3.740 |
| ml_sharpe               |                  -0.753 |                -0.968 |                   -1.841 |
| ml_max_drawdown         |                   0.077 |                 0.052 |                    0.095 |
| unfiltered_max_drawdown |                   1.970 |                 1.515 |                    1.384 |
| cal_auc                 |                   0.524 |                 0.521 |                    0.502 |
| cal_log_loss            |                   0.693 |                 0.693 |                    0.696 |
| ece                     |                   0.014 |                 0.011 |                    0.022 |
| permutation_auc         |                   0.501 |                 0.483 |                    0.492 |
| feature_shift_auc       |                   0.519 |                 0.518 |                    0.493 |
| cpcv_path_share         |                   1.000 |                 1.000 |                    1.000 |
| deflated_sharpe         |                   0.139 |                 0.060 |                    0.003 |
| tuning_score            |                   0.690 |                 0.691 |                    0.691 |
| n_trials                |                 100.000 |               100.000 |                  100.000 |

## Pre-registered criteria

|                        | expectancy_lift   | beats_random   | drawdown_ok   | holds_at_2x_costs   | cpcv_paths   | calibrated   |
|:-----------------------|:------------------|:---------------|:--------------|:--------------------|:-------------|:-------------|
| ('donchian', 'final')  | FAIL              | pass           | pass          | pass                | pass         | pass         |
| ('bb_rsi', 'final')    | FAIL              | FAIL           | pass          | pass                | pass         | pass         |
| ('ema_cross', 'final') | FAIL              | FAIL           | pass          | pass                | pass         | pass         |

## Per-scope statistics

| scope     |   variants |   total_trials |   pbo |
|:----------|-----------:|---------------:|------:|
| bb_rsi    |      1.000 |        300.000 |   nan |
| donchian  |      1.000 |        300.000 |   nan |
| ema_cross |      1.000 |        300.000 |   nan |

## SHAP stability: donchian / final

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0349 | 0.0109 |           1.0000 |
| strategy_state__mean_r_50        | 0.0259 | 0.0094 |           1.0000 |
| classic__bb_pct_b                | 0.0217 | 0.0096 |           1.0000 |
| price_return__ret_4              | 0.0215 | 0.0109 |           1.0000 |
| signal__breakout_atr             | 0.0204 | 0.0050 |           1.0000 |
| volume_flow__close_location      | 0.0199 | 0.0098 |           1.0000 |
| trend_noise__hurst               | 0.0161 | 0.0081 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0146 | 0.0085 |           1.0000 |
| classic__macd_hist_atr           | 0.0129 | 0.0061 |           1.0000 |
| strategy_state__win_rate_50      | 0.0118 | 0.0046 |           1.0000 |
| strategy_state__mean_r_20        | 0.0091 | 0.0039 |           1.0000 |
| calendar__hour_cos               | 0.0091 | 0.0047 |           1.0000 |
| volatility__atr_ratio            | 0.0081 | 0.0033 |           1.0000 |
| volume_flow__taker_buy_ratio     | 0.0080 | 0.0049 |           1.0000 |
| trend_noise__adx                 | 0.0077 | 0.0057 |           1.0000 |

## SHAP stability: bb_rsi / final

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0340 | 0.0110 |           1.0000 |
| strategy_state__mean_r_20        | 0.0267 | 0.0081 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0255 | 0.0125 |           1.0000 |
| trend_noise__adx                 | 0.0215 | 0.0087 |           1.0000 |
| signal__band_penetration         | 0.0200 | 0.0070 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0198 | 0.0092 |           1.0000 |
| trend_noise__hurst               | 0.0156 | 0.0100 |           1.0000 |
| volatility__garman_klass_24      | 0.0143 | 0.0064 |           1.0000 |
| volatility__parkinson_24         | 0.0137 | 0.0047 |           1.0000 |
| cross_asset__mkt_vol_ratio       | 0.0135 | 0.0061 |           1.0000 |
| strategy_state__win_rate_20      | 0.0096 | 0.0037 |           1.0000 |
| volatility__vol_ratio            | 0.0087 | 0.0018 |           1.0000 |
| strategy_state__mean_r_50        | 0.0071 | 0.0057 |           1.0000 |
| signal__log_bars_since_signal    | 0.0067 | 0.0038 |           1.0000 |
| volatility__atr_ratio            | 0.0067 | 0.0041 |           1.0000 |

## SHAP stability: ema_cross / final

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| cross_asset__mkt_vol_ratio       | 0.0140 | 0.0142 |           0.8750 |
| volatility__atr_ratio            | 0.0101 | 0.0093 |           1.0000 |
| classic__stoch_d                 | 0.0075 | 0.0073 |           0.7500 |
| trend_noise__efficiency_ratio_72 | 0.0068 | 0.0063 |           1.0000 |
| trend_noise__adx                 | 0.0066 | 0.0073 |           0.7500 |
| volume_flow__taker_buy_ratio     | 0.0060 | 0.0057 |           0.8750 |
| trend_noise__hurst               | 0.0060 | 0.0077 |           0.8750 |
| trend_noise__efficiency_ratio_24 | 0.0060 | 0.0064 |           0.8750 |
| volatility__parkinson_168        | 0.0051 | 0.0051 |           0.7500 |
| price_return__dist_sma200_atr    | 0.0046 | 0.0066 |           0.6250 |
| price_return__ret_72             | 0.0043 | 0.0058 |           0.7500 |
| volatility__atr_pct              | 0.0042 | 0.0044 |           0.7500 |
| volatility__parkinson_24         | 0.0035 | 0.0033 |           0.8750 |
| volatility__garman_klass_24      | 0.0032 | 0.0027 |           0.8750 |
| classic__bb_pct_b                | 0.0030 | 0.0029 |           0.7500 |
