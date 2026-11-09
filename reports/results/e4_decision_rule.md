# e4_decision_rule

No calibration, Platt and isotonic, crossed with a fixed threshold, top-quantile coverage and linear sizing from calibrated probability. Judged on calibration error and net expectancy.

Expectancy in R per trade; differences are ML minus unfiltered with stationary-bootstrap intervals; random percentile places the ML filter in the distribution of random filters at equal coverage; controls (permutation, feature shift) should show AUC near 0.5 or a drop.

## Results

|                         |   ('donchian', 'calibrator=none_decision=fixed_threshold-threshold0.5') |   ('bb_rsi', 'calibrator=none_decision=fixed_threshold-threshold0.5') |   ('donchian', 'calibrator=none_decision=top_quantile-coverage0.5') |   ('bb_rsi', 'calibrator=none_decision=top_quantile-coverage0.5') |   ('donchian', 'calibrator=none_decision=linear_size-p_low0.5-p_high0.65') |   ('bb_rsi', 'calibrator=none_decision=linear_size-p_low0.5-p_high0.65') |   ('donchian', 'calibrator=platt_decision=fixed_threshold-threshold0.5') |   ('bb_rsi', 'calibrator=platt_decision=fixed_threshold-threshold0.5') |   ('donchian', 'calibrator=platt_decision=top_quantile-coverage0.5') |   ('bb_rsi', 'calibrator=platt_decision=top_quantile-coverage0.5') |   ('donchian', 'calibrator=platt_decision=linear_size-p_low0.5-p_high0.65') |   ('bb_rsi', 'calibrator=platt_decision=linear_size-p_low0.5-p_high0.65') |   ('donchian', 'calibrator=isotonic_decision=fixed_threshold-threshold0.5') |   ('bb_rsi', 'calibrator=isotonic_decision=fixed_threshold-threshold0.5') |   ('donchian', 'calibrator=isotonic_decision=top_quantile-coverage0.5') |   ('bb_rsi', 'calibrator=isotonic_decision=top_quantile-coverage0.5') |   ('donchian', 'calibrator=isotonic_decision=linear_size-p_low0.5-p_high0.65') |   ('bb_rsi', 'calibrator=isotonic_decision=linear_size-p_low0.5-p_high0.65') |
|:------------------------|------------------------------------------------------------------------:|----------------------------------------------------------------------:|--------------------------------------------------------------------:|------------------------------------------------------------------:|---------------------------------------------------------------------------:|-------------------------------------------------------------------------:|-------------------------------------------------------------------------:|-----------------------------------------------------------------------:|---------------------------------------------------------------------:|-------------------------------------------------------------------:|----------------------------------------------------------------------------:|--------------------------------------------------------------------------:|----------------------------------------------------------------------------:|--------------------------------------------------------------------------:|------------------------------------------------------------------------:|----------------------------------------------------------------------:|-------------------------------------------------------------------------------:|-----------------------------------------------------------------------------:|
| coverage                |                                                                   0.377 |                                                                 0.185 |                                                               0.559 |                                                             0.543 |                                                                      0.377 |                                                                    0.185 |                                                                    0.352 |                                                                  0.437 |                                                                0.559 |                                                              0.531 |                                                                       0.352 |                                                                     0.437 |                                                                       0.392 |                                                                     0.477 |                                                                   0.689 |                                                                 0.683 |                                                                          0.392 |                                                                        0.477 |
| unfiltered_expectancy_r |                                                                  -0.108 |                                                                -0.165 |                                                              -0.108 |                                                            -0.165 |                                                                     -0.108 |                                                                   -0.165 |                                                                   -0.108 |                                                                 -0.165 |                                                               -0.108 |                                                             -0.165 |                                                                      -0.108 |                                                                    -0.165 |                                                                      -0.108 |                                                                    -0.165 |                                                                  -0.108 |                                                                -0.165 |                                                                         -0.108 |                                                                       -0.165 |
| ml_expectancy_r         |                                                                  -0.049 |                                                                -0.073 |                                                              -0.048 |                                                            -0.128 |                                                                     -0.014 |                                                                   -0.056 |                                                                   -0.022 |                                                                 -0.120 |                                                               -0.048 |                                                             -0.137 |                                                                       0.021 |                                                                    -0.108 |                                                                      -0.045 |                                                                    -0.133 |                                                                  -0.078 |                                                                -0.138 |                                                                          0.015 |                                                                       -0.104 |
| expectancy_diff         |                                                                   0.059 |                                                                 0.092 |                                                               0.060 |                                                             0.038 |                                                                      0.094 |                                                                    0.109 |                                                                    0.086 |                                                                  0.045 |                                                                0.060 |                                                              0.029 |                                                                       0.129 |                                                                     0.057 |                                                                       0.063 |                                                                     0.032 |                                                                   0.030 |                                                                 0.027 |                                                                          0.123 |                                                                        0.062 |
| expectancy_diff_low     |                                                                   0.021 |                                                                 0.015 |                                                               0.037 |                                                            -0.003 |                                                                      0.030 |                                                                   -0.033 |                                                                    0.045 |                                                                 -0.006 |                                                                0.037 |                                                             -0.011 |                                                                       0.077 |                                                                    -0.033 |                                                                       0.028 |                                                                    -0.013 |                                                                   0.013 |                                                                -0.000 |                                                                          0.070 |                                                                       -0.002 |
| expectancy_diff_high    |                                                                   0.096 |                                                                 0.176 |                                                               0.087 |                                                             0.078 |                                                                      0.154 |                                                                    0.246 |                                                                    0.125 |                                                                  0.095 |                                                                0.087 |                                                              0.071 |                                                                       0.178 |                                                                     0.144 |                                                                       0.101 |                                                                     0.082 |                                                                   0.047 |                                                                 0.058 |                                                                          0.173 |                                                                        0.125 |
| random_percentile       |                                                                  99.900 |                                                                99.100 |                                                             100.000 |                                                            98.900 |                                                                    100.000 |                                                                   99.800 |                                                                  100.000 |                                                                 98.700 |                                                              100.000 |                                                             95.100 |                                                                     100.000 |                                                                    99.600 |                                                                      99.900 |                                                                    95.100 |                                                                  99.900 |                                                                98.200 |                                                                        100.000 |                                                                       99.900 |
| rule_expectancy_r       |                                                                  -0.115 |                                                                -0.151 |                                                              -0.115 |                                                            -0.151 |                                                                     -0.115 |                                                                   -0.151 |                                                                   -0.115 |                                                                 -0.151 |                                                               -0.115 |                                                             -0.151 |                                                                      -0.115 |                                                                    -0.151 |                                                                      -0.115 |                                                                    -0.151 |                                                                  -0.115 |                                                                -0.151 |                                                                         -0.115 |                                                                       -0.151 |
| expectancy_diff_2x      |                                                                   0.052 |                                                                 0.109 |                                                               0.062 |                                                             0.043 |                                                                      0.091 |                                                                    0.130 |                                                                    0.085 |                                                                  0.050 |                                                                0.062 |                                                              0.034 |                                                                       0.132 |                                                                     0.069 |                                                                       0.061 |                                                                     0.035 |                                                                   0.032 |                                                                 0.031 |                                                                          0.123 |                                                                        0.074 |
| unfiltered_sharpe       |                                                                  -3.021 |                                                                -3.501 |                                                              -3.021 |                                                            -3.501 |                                                                     -3.021 |                                                                   -3.501 |                                                                   -3.021 |                                                                 -3.501 |                                                               -3.021 |                                                             -3.501 |                                                                      -3.021 |                                                                    -3.501 |                                                                      -3.021 |                                                                    -3.501 |                                                                  -3.021 |                                                                -3.501 |                                                                         -3.021 |                                                                       -3.501 |
| ml_sharpe               |                                                                  -0.943 |                                                                -0.754 |                                                              -1.056 |                                                            -2.140 |                                                                     -0.179 |                                                                   -0.428 |                                                                   -0.391 |                                                                 -1.856 |                                                               -1.056 |                                                             -2.260 |                                                                       0.268 |                                                                    -1.158 |                                                                      -0.846 |                                                                    -2.067 |                                                                  -1.906 |                                                                -2.583 |                                                                          0.212 |                                                                       -1.377 |
| ml_max_drawdown         |                                                                   0.625 |                                                                 0.227 |                                                               0.680 |                                                             1.111 |                                                                      0.085 |                                                                    0.048 |                                                                    0.348 |                                                                  0.852 |                                                                0.680 |                                                              1.163 |                                                                       0.053 |                                                                     0.196 |                                                                       0.513 |                                                                     1.020 |                                                                   1.307 |                                                                 1.510 |                                                                          0.067 |                                                                        0.259 |
| unfiltered_max_drawdown |                                                                   2.533 |                                                                 2.627 |                                                               2.533 |                                                             2.627 |                                                                      2.533 |                                                                    2.627 |                                                                    2.533 |                                                                  2.627 |                                                                2.533 |                                                              2.627 |                                                                       2.533 |                                                                     2.627 |                                                                       2.533 |                                                                     2.627 |                                                                   2.533 |                                                                 2.627 |                                                                          2.533 |                                                                        2.627 |
| cal_auc                 |                                                                   0.532 |                                                                 0.522 |                                                               0.532 |                                                             0.522 |                                                                      0.532 |                                                                    0.522 |                                                                    0.529 |                                                                  0.515 |                                                                0.529 |                                                              0.515 |                                                                       0.529 |                                                                     0.515 |                                                                       0.527 |                                                                     0.512 |                                                                   0.527 |                                                                 0.512 |                                                                          0.527 |                                                                        0.512 |
| cal_log_loss            |                                                                   0.691 |                                                                 0.693 |                                                               0.691 |                                                             0.693 |                                                                      0.691 |                                                                    0.693 |                                                                    0.692 |                                                                  0.695 |                                                                0.692 |                                                              0.695 |                                                                       0.692 |                                                                     0.695 |                                                                       0.711 |                                                                     0.713 |                                                                   0.711 |                                                                 0.713 |                                                                          0.711 |                                                                        0.713 |
| ece                     |                                                                   0.011 |                                                                 0.019 |                                                               0.011 |                                                             0.019 |                                                                      0.011 |                                                                    0.019 |                                                                    0.013 |                                                                  0.026 |                                                                0.013 |                                                              0.026 |                                                                       0.013 |                                                                     0.026 |                                                                       0.038 |                                                                     0.047 |                                                                   0.038 |                                                                 0.047 |                                                                          0.038 |                                                                        0.047 |
| permutation_auc         |                                                                   0.500 |                                                                 0.508 |                                                               0.500 |                                                             0.508 |                                                                      0.500 |                                                                    0.508 |                                                                    0.507 |                                                                  0.519 |                                                                0.507 |                                                              0.519 |                                                                       0.507 |                                                                     0.519 |                                                                       0.508 |                                                                     0.531 |                                                                   0.508 |                                                                 0.531 |                                                                          0.508 |                                                                        0.531 |
| feature_shift_auc       |                                                                   0.518 |                                                                 0.513 |                                                               0.518 |                                                             0.513 |                                                                      0.518 |                                                                    0.513 |                                                                    0.521 |                                                                  0.514 |                                                                0.521 |                                                              0.514 |                                                                       0.521 |                                                                     0.514 |                                                                       0.519 |                                                                     0.518 |                                                                   0.519 |                                                                 0.518 |                                                                          0.519 |                                                                        0.518 |
| deflated_sharpe         |                                                                   0.000 |                                                                 0.000 |                                                               0.000 |                                                             0.000 |                                                                      0.000 |                                                                    0.000 |                                                                    0.000 |                                                                  0.000 |                                                                0.000 |                                                              0.000 |                                                                       0.000 |                                                                     0.000 |                                                                       0.000 |                                                                     0.000 |                                                                   0.000 |                                                                 0.000 |                                                                          0.000 |                                                                        0.000 |
| tuning_score            |                                                                   0.691 |                                                                 0.690 |                                                               0.691 |                                                             0.690 |                                                                      0.691 |                                                                    0.690 |                                                                    0.691 |                                                                  0.690 |                                                                0.691 |                                                              0.690 |                                                                       0.691 |                                                                     0.690 |                                                                       0.691 |                                                                     0.690 |                                                                   0.691 |                                                                 0.690 |                                                                          0.691 |                                                                        0.690 |
| n_trials                |                                                                 100.000 |                                                               100.000 |                                                             100.000 |                                                           100.000 |                                                                    100.000 |                                                                  100.000 |                                                                  100.000 |                                                                100.000 |                                                              100.000 |                                                            100.000 |                                                                     100.000 |                                                                   100.000 |                                                                     100.000 |                                                                   100.000 |                                                                 100.000 |                                                               100.000 |                                                                        100.000 |                                                                      100.000 |

## Pre-registered criteria

|                                                                              | expectancy_lift   | beats_random   | drawdown_ok   | holds_at_2x_costs   | cpcv_paths   | calibrated   |
|:-----------------------------------------------------------------------------|:------------------|:---------------|:--------------|:--------------------|:-------------|:-------------|
| ('donchian', 'calibrator=none_decision=fixed_threshold-threshold0.5')        | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'calibrator=none_decision=fixed_threshold-threshold0.5')          | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'calibrator=none_decision=top_quantile-coverage0.5')            | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'calibrator=none_decision=top_quantile-coverage0.5')              | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'calibrator=none_decision=linear_size-p_low0.5-p_high0.65')     | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'calibrator=none_decision=linear_size-p_low0.5-p_high0.65')       | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'calibrator=platt_decision=fixed_threshold-threshold0.5')       | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'calibrator=platt_decision=fixed_threshold-threshold0.5')         | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'calibrator=platt_decision=top_quantile-coverage0.5')           | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'calibrator=platt_decision=top_quantile-coverage0.5')             | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'calibrator=platt_decision=linear_size-p_low0.5-p_high0.65')    | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'calibrator=platt_decision=linear_size-p_low0.5-p_high0.65')      | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'calibrator=isotonic_decision=fixed_threshold-threshold0.5')    | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'calibrator=isotonic_decision=fixed_threshold-threshold0.5')      | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'calibrator=isotonic_decision=top_quantile-coverage0.5')        | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'calibrator=isotonic_decision=top_quantile-coverage0.5')          | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'calibrator=isotonic_decision=linear_size-p_low0.5-p_high0.65') | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'calibrator=isotonic_decision=linear_size-p_low0.5-p_high0.65')   | FAIL              | pass           | pass          | pass                | n/a          | pass         |

## Per-scope statistics

| scope    |   variants |   total_trials |   pbo |
|:---------|-----------:|---------------:|------:|
| bb_rsi   |      9.000 |       1800.000 | 0.000 |
| donchian |      9.000 |       1800.000 | 0.010 |

## SHAP stability: donchian / calibrator=none_decision=fixed_threshold-threshold0.5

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

## SHAP stability: bb_rsi / calibrator=none_decision=fixed_threshold-threshold0.5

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

## SHAP stability: donchian / calibrator=none_decision=top_quantile-coverage0.5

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

## SHAP stability: bb_rsi / calibrator=none_decision=top_quantile-coverage0.5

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

## SHAP stability: donchian / calibrator=none_decision=linear_size-p_low0.5-p_high0.65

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

## SHAP stability: bb_rsi / calibrator=none_decision=linear_size-p_low0.5-p_high0.65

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

## SHAP stability: donchian / calibrator=platt_decision=fixed_threshold-threshold0.5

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

## SHAP stability: bb_rsi / calibrator=platt_decision=fixed_threshold-threshold0.5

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

## SHAP stability: donchian / calibrator=platt_decision=top_quantile-coverage0.5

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

## SHAP stability: bb_rsi / calibrator=platt_decision=top_quantile-coverage0.5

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

## SHAP stability: donchian / calibrator=platt_decision=linear_size-p_low0.5-p_high0.65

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

## SHAP stability: bb_rsi / calibrator=platt_decision=linear_size-p_low0.5-p_high0.65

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

## SHAP stability: donchian / calibrator=isotonic_decision=fixed_threshold-threshold0.5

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

## SHAP stability: bb_rsi / calibrator=isotonic_decision=fixed_threshold-threshold0.5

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

## SHAP stability: donchian / calibrator=isotonic_decision=top_quantile-coverage0.5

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

## SHAP stability: bb_rsi / calibrator=isotonic_decision=top_quantile-coverage0.5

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

## SHAP stability: donchian / calibrator=isotonic_decision=linear_size-p_low0.5-p_high0.65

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

## SHAP stability: bb_rsi / calibrator=isotonic_decision=linear_size-p_low0.5-p_high0.65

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
