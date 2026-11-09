# e3_training_scope

Per-strategy models (default) vs a single model pooled across strategies, both pooled across instruments. Pooled uniqueness weights are recomputed over all strategies' trades.

Expectancy in R per trade; differences are ML minus unfiltered with stationary-bootstrap intervals; random percentile places the ML filter in the distribution of random filters at equal coverage; controls (permutation, feature shift) should show AUC near 0.5 or a drop.

## Results

|                         |   ('donchian', 'per_strategy') |   ('bb_rsi', 'per_strategy') |   ('pooled', 'pooled') |
|:------------------------|-------------------------------:|-----------------------------:|-----------------------:|
| coverage                |                          0.689 |                        0.683 |                  0.684 |
| unfiltered_expectancy_r |                         -0.108 |                       -0.165 |                 -0.131 |
| ml_expectancy_r         |                         -0.078 |                       -0.138 |                 -0.104 |
| expectancy_diff         |                          0.030 |                        0.027 |                  0.027 |
| expectancy_diff_low     |                          0.013 |                       -0.000 |                  0.010 |
| expectancy_diff_high    |                          0.047 |                        0.058 |                  0.046 |
| random_percentile       |                         99.900 |                       98.200 |                100.000 |
| rule_expectancy_r       |                         -0.115 |                       -0.151 |                 -0.130 |
| expectancy_diff_2x      |                          0.032 |                        0.031 |                  0.030 |
| unfiltered_sharpe       |                         -3.021 |                       -3.501 |                 -8.105 |
| ml_sharpe               |                         -1.906 |                       -2.583 |                 -4.602 |
| ml_max_drawdown         |                          1.307 |                        1.510 |                  2.807 |
| unfiltered_max_drawdown |                          2.533 |                        2.627 |                  5.122 |
| cal_auc                 |                          0.527 |                        0.512 |                  0.513 |
| cal_log_loss            |                          0.711 |                        0.713 |                  0.706 |
| ece                     |                          0.038 |                        0.047 |                  0.030 |
| permutation_auc         |                          0.508 |                        0.531 |                  0.505 |
| feature_shift_auc       |                          0.519 |                        0.518 |                  0.502 |
| deflated_sharpe         |                          0.000 |                        0.000 |                  0.000 |
| n_trials                |                        100.000 |                      100.000 |                100.000 |

## Pre-registered criteria

|                              | expectancy_lift   | beats_random   | drawdown_ok   | holds_at_2x_costs   | cpcv_paths   | calibrated   |
|:-----------------------------|:------------------|:---------------|:--------------|:--------------------|:-------------|:-------------|
| ('donchian', 'per_strategy') | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'per_strategy')   | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('pooled', 'pooled')         | pass              | pass           | pass          | pass                | n/a          | pass         |

## Per-scope statistics

| scope    |   variants |   total_trials |   pbo |
|:---------|-----------:|---------------:|------:|
| bb_rsi   |      1.000 |        300.000 |   nan |
| donchian |      1.000 |        300.000 |   nan |
| pooled   |      1.000 |        300.000 |   nan |

## SHAP stability: donchian / per_strategy

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0630 | 0.0291 |           0.9231 |
| price_return__ret_4              | 0.0311 | 0.0256 |           1.0000 |
| classic__macd_hist_atr           | 0.0256 | 0.0188 |           0.9231 |
| trend_noise__efficiency_ratio_24 | 0.0252 | 0.0236 |           0.9231 |
| signal__breakout_atr             | 0.0186 | 0.0137 |           0.9231 |
| volume_flow__close_location      | 0.0182 | 0.0223 |           0.6923 |
| trend_noise__hurst               | 0.0180 | 0.0116 |           0.9231 |
| strategy_state__mean_r_50        | 0.0179 | 0.0174 |           0.7692 |
| signal__log_bars_since_signal    | 0.0136 | 0.0208 |           0.6923 |
| classic__bb_pct_b                | 0.0135 | 0.0129 |           0.8462 |
| strategy_state__mean_r_20        | 0.0124 | 0.0135 |           0.7692 |
| volatility__atr_ratio            | 0.0102 | 0.0080 |           0.9231 |
| volume_flow__taker_buy_ratio     | 0.0097 | 0.0144 |           0.4615 |
| calendar__hour_sin               | 0.0092 | 0.0172 |           0.6154 |
| calendar__hour_cos               | 0.0092 | 0.0098 |           0.8462 |

## SHAP stability: bb_rsi / per_strategy

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0412 | 0.0312 |           0.8462 |
| strategy_state__mean_r_20        | 0.0309 | 0.0234 |           0.8462 |
| volume_flow__rel_volume_z        | 0.0279 | 0.0225 |           0.9231 |
| trend_noise__variance_ratio_24   | 0.0165 | 0.0169 |           0.6923 |
| signal__band_penetration         | 0.0148 | 0.0161 |           0.6923 |
| volume_flow__amihud_rel          | 0.0145 | 0.0154 |           0.6923 |
| trend_noise__hurst               | 0.0124 | 0.0125 |           0.6154 |
| price_return__ret_72             | 0.0121 | 0.0128 |           0.6923 |
| trend_noise__adx                 | 0.0108 | 0.0123 |           0.6923 |
| price_return__dist_sma200_atr    | 0.0098 | 0.0102 |           0.6923 |
| volatility__garman_klass_24      | 0.0091 | 0.0082 |           0.7692 |
| classic__macd_hist_atr           | 0.0080 | 0.0074 |           0.7692 |
| cross_asset__mkt_vol_ratio       | 0.0079 | 0.0112 |           0.6923 |
| volume_flow__close_location      | 0.0073 | 0.0086 |           0.5385 |
| strategy_state__win_rate_20      | 0.0068 | 0.0058 |           0.6923 |

## SHAP stability: pooled / pooled

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| signal__breakout_atr             | 0.0168 | 0.0144 |           0.9231 |
| strategy_state__mean_r_20        | 0.0162 | 0.0140 |           1.0000 |
| strategy_state__mean_r_50        | 0.0117 | 0.0117 |           0.7692 |
| price_return__ret_4              | 0.0100 | 0.0084 |           0.8462 |
| signal__band_penetration         | 0.0096 | 0.0100 |           0.6923 |
| classic__bb_pct_b                | 0.0090 | 0.0100 |           0.6923 |
| signal__channel_width_atr        | 0.0074 | 0.0081 |           0.8462 |
| trend_noise__efficiency_ratio_72 | 0.0069 | 0.0070 |           0.8462 |
| volatility__vol_ratio            | 0.0069 | 0.0067 |           0.6923 |
| volume_flow__close_location      | 0.0069 | 0.0077 |           0.6154 |
| volatility__atr_ratio            | 0.0062 | 0.0062 |           0.7692 |
| volume_flow__taker_buy_ratio_24  | 0.0057 | 0.0057 |           0.7692 |
| volume_flow__rel_volume_z        | 0.0053 | 0.0057 |           0.6154 |
| signal__log_bars_since_signal    | 0.0048 | 0.0048 |           0.8462 |
| strategy_state__win_rate_50      | 0.0044 | 0.0043 |           0.6923 |
