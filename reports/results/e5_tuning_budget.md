# e5_tuning_budget

Log loss vs precision at fixed coverage as the tuning objective, at 25, 100 and 300 Optuna trials. Inner-CV score vs outer walk-forward score shows how much the search overfits.

Expectancy in R per trade; differences are ML minus unfiltered with stationary-bootstrap intervals; random percentile places the ML filter in the distribution of random filters at equal coverage; controls (permutation, feature shift) should show AUC near 0.5 or a drop.

## Results

|                         |   ('donchian', 'tuning_metric=log_loss_n_trials=25') |   ('bb_rsi', 'tuning_metric=log_loss_n_trials=25') |   ('donchian', 'tuning_metric=log_loss_n_trials=100') |   ('bb_rsi', 'tuning_metric=log_loss_n_trials=100') |   ('donchian', 'tuning_metric=log_loss_n_trials=300') |   ('bb_rsi', 'tuning_metric=log_loss_n_trials=300') |   ('donchian', 'tuning_metric=precision_at_coverage_n_trials=25') |   ('bb_rsi', 'tuning_metric=precision_at_coverage_n_trials=25') |   ('donchian', 'tuning_metric=precision_at_coverage_n_trials=100') |   ('bb_rsi', 'tuning_metric=precision_at_coverage_n_trials=100') |   ('donchian', 'tuning_metric=precision_at_coverage_n_trials=300') |   ('bb_rsi', 'tuning_metric=precision_at_coverage_n_trials=300') |
|:------------------------|-----------------------------------------------------:|---------------------------------------------------:|------------------------------------------------------:|----------------------------------------------------:|------------------------------------------------------:|----------------------------------------------------:|------------------------------------------------------------------:|----------------------------------------------------------------:|-------------------------------------------------------------------:|-----------------------------------------------------------------:|-------------------------------------------------------------------:|-----------------------------------------------------------------:|
| coverage                |                                                0.592 |                                              0.665 |                                                 0.689 |                                               0.683 |                                                 0.698 |                                               0.710 |                                                             0.672 |                                                           0.673 |                                                              0.630 |                                                            0.649 |                                                              0.600 |                                                            0.649 |
| unfiltered_expectancy_r |                                               -0.108 |                                             -0.165 |                                                -0.108 |                                              -0.165 |                                                -0.108 |                                              -0.165 |                                                            -0.108 |                                                          -0.165 |                                                             -0.108 |                                                           -0.165 |                                                             -0.108 |                                                           -0.165 |
| ml_expectancy_r         |                                               -0.065 |                                             -0.127 |                                                -0.078 |                                              -0.138 |                                                -0.075 |                                              -0.138 |                                                            -0.050 |                                                          -0.140 |                                                             -0.060 |                                                           -0.132 |                                                             -0.036 |                                                           -0.132 |
| expectancy_diff         |                                                0.043 |                                              0.038 |                                                 0.030 |                                               0.027 |                                                 0.033 |                                               0.027 |                                                             0.057 |                                                           0.026 |                                                              0.047 |                                                            0.033 |                                                              0.072 |                                                            0.033 |
| expectancy_diff_low     |                                                0.017 |                                              0.010 |                                                 0.013 |                                              -0.000 |                                                 0.012 |                                               0.004 |                                                             0.036 |                                                          -0.002 |                                                              0.022 |                                                            0.006 |                                                              0.045 |                                                            0.006 |
| expectancy_diff_high    |                                                0.070 |                                              0.067 |                                                 0.047 |                                               0.058 |                                                 0.055 |                                               0.054 |                                                             0.082 |                                                           0.055 |                                                              0.074 |                                                            0.061 |                                                              0.100 |                                                            0.061 |
| random_percentile       |                                              100.000 |                                             99.900 |                                                99.900 |                                              98.200 |                                               100.000 |                                              98.900 |                                                           100.000 |                                                          98.500 |                                                            100.000 |                                                           99.500 |                                                            100.000 |                                                           99.500 |
| rule_expectancy_r       |                                               -0.115 |                                             -0.151 |                                                -0.115 |                                              -0.151 |                                                -0.115 |                                              -0.151 |                                                            -0.115 |                                                          -0.151 |                                                             -0.115 |                                                           -0.151 |                                                             -0.115 |                                                           -0.151 |
| expectancy_diff_2x      |                                                0.042 |                                              0.039 |                                                 0.032 |                                               0.031 |                                                 0.033 |                                               0.026 |                                                             0.060 |                                                           0.025 |                                                              0.048 |                                                            0.036 |                                                              0.073 |                                                            0.036 |
| unfiltered_sharpe       |                                               -3.021 |                                             -3.501 |                                                -3.021 |                                              -3.501 |                                                -3.021 |                                              -3.501 |                                                            -3.021 |                                                          -3.501 |                                                             -3.021 |                                                           -3.501 |                                                             -3.021 |                                                           -3.501 |
| ml_sharpe               |                                               -1.474 |                                             -2.318 |                                                -1.906 |                                              -2.583 |                                                -1.853 |                                              -2.563 |                                                            -1.202 |                                                          -2.582 |                                                             -1.425 |                                                           -2.436 |                                                             -0.824 |                                                           -2.436 |
| ml_max_drawdown         |                                                0.995 |                                              1.367 |                                                 1.307 |                                               1.510 |                                                 1.268 |                                               1.567 |                                                             0.833 |                                                           1.529 |                                                              0.952 |                                                            1.389 |                                                              0.724 |                                                            1.389 |
| unfiltered_max_drawdown |                                                2.533 |                                              2.627 |                                                 2.533 |                                               2.627 |                                                 2.533 |                                               2.627 |                                                             2.533 |                                                           2.627 |                                                              2.533 |                                                            2.627 |                                                              2.533 |                                                            2.627 |
| cal_auc                 |                                                0.525 |                                              0.521 |                                                 0.527 |                                               0.512 |                                                 0.528 |                                               0.518 |                                                             0.534 |                                                           0.508 |                                                              0.541 |                                                            0.520 |                                                              0.538 |                                                            0.520 |
| cal_log_loss            |                                                0.710 |                                              0.747 |                                                 0.711 |                                               0.713 |                                                 0.703 |                                               0.728 |                                                             0.713 |                                                           0.721 |                                                              0.708 |                                                            0.711 |                                                              0.718 |                                                            0.711 |
| ece                     |                                                0.044 |                                              0.044 |                                                 0.038 |                                               0.047 |                                                 0.032 |                                               0.041 |                                                             0.027 |                                                           0.040 |                                                              0.025 |                                                            0.036 |                                                              0.038 |                                                            0.036 |
| permutation_auc         |                                                0.510 |                                              0.519 |                                                 0.508 |                                               0.531 |                                                 0.511 |                                               0.537 |                                                             0.492 |                                                           0.515 |                                                              0.500 |                                                            0.521 |                                                              0.501 |                                                            0.521 |
| feature_shift_auc       |                                                0.525 |                                              0.517 |                                                 0.519 |                                               0.518 |                                                 0.516 |                                               0.521 |                                                             0.522 |                                                           0.523 |                                                              0.522 |                                                            0.516 |                                                              0.524 |                                                            0.516 |
| deflated_sharpe         |                                                0.000 |                                              0.000 |                                                 0.000 |                                               0.000 |                                                 0.000 |                                               0.000 |                                                             0.000 |                                                           0.000 |                                                              0.000 |                                                            0.000 |                                                              0.000 |                                                            0.000 |
| n_trials                |                                               25.000 |                                             25.000 |                                               100.000 |                                             100.000 |                                               300.000 |                                             300.000 |                                                            25.000 |                                                          25.000 |                                                            100.000 |                                                          100.000 |                                                            300.000 |                                                          300.000 |

## Pre-registered criteria

|                                                                  | expectancy_lift   | beats_random   | drawdown_ok   | holds_at_2x_costs   | cpcv_paths   | calibrated   |
|:-----------------------------------------------------------------|:------------------|:---------------|:--------------|:--------------------|:-------------|:-------------|
| ('donchian', 'tuning_metric=log_loss_n_trials=25')               | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'tuning_metric=log_loss_n_trials=25')                 | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'tuning_metric=log_loss_n_trials=100')              | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'tuning_metric=log_loss_n_trials=100')                | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'tuning_metric=log_loss_n_trials=300')              | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'tuning_metric=log_loss_n_trials=300')                | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'tuning_metric=precision_at_coverage_n_trials=25')  | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'tuning_metric=precision_at_coverage_n_trials=25')    | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'tuning_metric=precision_at_coverage_n_trials=100') | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'tuning_metric=precision_at_coverage_n_trials=100')   | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'tuning_metric=precision_at_coverage_n_trials=300') | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'tuning_metric=precision_at_coverage_n_trials=300')   | pass              | pass           | pass          | pass                | n/a          | pass         |

## Per-scope statistics

| scope    |   variants |   total_trials |   pbo |
|:---------|-----------:|---------------:|------:|
| bb_rsi   |      6.000 |       1700.000 | 0.562 |
| donchian |      6.000 |       1700.000 | 0.050 |

## SHAP stability: donchian / tuning_metric=log_loss_n_trials=25

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0394 | 0.0187 |           1.0000 |
| price_return__ret_4              | 0.0216 | 0.0155 |           1.0000 |
| trend_noise__hurst               | 0.0152 | 0.0104 |           1.0000 |
| signal__breakout_atr             | 0.0135 | 0.0063 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0132 | 0.0117 |           1.0000 |
| classic__macd_hist_atr           | 0.0118 | 0.0069 |           1.0000 |
| strategy_state__mean_r_20        | 0.0114 | 0.0071 |           1.0000 |
| classic__bb_pct_b                | 0.0110 | 0.0082 |           1.0000 |
| volatility__atr_ratio            | 0.0106 | 0.0111 |           1.0000 |
| volume_flow__close_location      | 0.0105 | 0.0101 |           0.9231 |
| signal__log_bars_since_signal    | 0.0102 | 0.0126 |           1.0000 |
| strategy_state__mean_r_50        | 0.0091 | 0.0093 |           1.0000 |
| classic__stoch_d                 | 0.0067 | 0.0060 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0064 | 0.0047 |           0.9231 |
| price_return__dist_sma200_atr    | 0.0056 | 0.0048 |           1.0000 |

## SHAP stability: bb_rsi / tuning_metric=log_loss_n_trials=25

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0337 | 0.0262 |           1.0000 |
| volume_flow__rel_volume_z        | 0.0249 | 0.0207 |           1.0000 |
| strategy_state__mean_r_20        | 0.0222 | 0.0199 |           1.0000 |
| trend_noise__hurst               | 0.0136 | 0.0111 |           0.8462 |
| trend_noise__variance_ratio_24   | 0.0124 | 0.0110 |           1.0000 |
| signal__band_penetration         | 0.0123 | 0.0105 |           0.9231 |
| cross_asset__mkt_vol_ratio       | 0.0099 | 0.0134 |           0.8462 |
| volume_flow__amihud_rel          | 0.0096 | 0.0092 |           0.8462 |
| trend_noise__adx                 | 0.0092 | 0.0096 |           0.8462 |
| volatility__garman_klass_24      | 0.0085 | 0.0070 |           1.0000 |
| price_return__dist_sma200_atr    | 0.0068 | 0.0063 |           0.7692 |
| volatility__vol_ratio            | 0.0068 | 0.0070 |           1.0000 |
| price_return__ret_72             | 0.0066 | 0.0091 |           1.0000 |
| volume_flow__taker_buy_ratio     | 0.0061 | 0.0065 |           0.7692 |
| strategy_state__win_rate_20      | 0.0059 | 0.0048 |           0.7692 |

## SHAP stability: donchian / tuning_metric=log_loss_n_trials=100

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

## SHAP stability: bb_rsi / tuning_metric=log_loss_n_trials=100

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

## SHAP stability: donchian / tuning_metric=log_loss_n_trials=300

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0646 | 0.0270 |           0.9231 |
| price_return__ret_4              | 0.0294 | 0.0229 |           1.0000 |
| classic__macd_hist_atr           | 0.0240 | 0.0169 |           0.9231 |
| trend_noise__efficiency_ratio_24 | 0.0212 | 0.0229 |           0.8462 |
| volume_flow__close_location      | 0.0174 | 0.0243 |           0.5385 |
| signal__breakout_atr             | 0.0168 | 0.0127 |           0.9231 |
| strategy_state__mean_r_50        | 0.0157 | 0.0140 |           0.7692 |
| trend_noise__hurst               | 0.0153 | 0.0111 |           0.8462 |
| classic__bb_pct_b                | 0.0124 | 0.0110 |           0.8462 |
| signal__log_bars_since_signal    | 0.0113 | 0.0216 |           0.6154 |
| classic__bb_bandwidth            | 0.0111 | 0.0133 |           0.7692 |
| strategy_state__mean_r_20        | 0.0110 | 0.0119 |           0.8462 |
| volatility__atr_ratio            | 0.0106 | 0.0058 |           0.8462 |
| calendar__hour_sin               | 0.0086 | 0.0196 |           0.3846 |
| calendar__hour_cos               | 0.0085 | 0.0099 |           0.6154 |

## SHAP stability: bb_rsi / tuning_metric=log_loss_n_trials=300

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0454 | 0.0334 |           0.6923 |
| volume_flow__rel_volume_z        | 0.0300 | 0.0243 |           1.0000 |
| strategy_state__mean_r_20        | 0.0297 | 0.0253 |           0.9231 |
| signal__band_penetration         | 0.0178 | 0.0169 |           0.6923 |
| volume_flow__amihud_rel          | 0.0161 | 0.0150 |           0.6923 |
| trend_noise__hurst               | 0.0151 | 0.0156 |           0.6154 |
| price_return__ret_72             | 0.0134 | 0.0148 |           0.6154 |
| trend_noise__variance_ratio_24   | 0.0120 | 0.0145 |           0.5385 |
| trend_noise__adx                 | 0.0117 | 0.0117 |           0.8462 |
| volatility__garman_klass_24      | 0.0113 | 0.0102 |           0.7692 |
| price_return__dist_sma200_atr    | 0.0111 | 0.0092 |           0.6923 |
| cross_asset__mkt_vol_ratio       | 0.0086 | 0.0118 |           0.6154 |
| classic__macd_hist_atr           | 0.0078 | 0.0086 |           0.6154 |
| strategy_state__win_rate_20      | 0.0078 | 0.0078 |           0.6154 |
| volume_flow__close_location      | 0.0078 | 0.0096 |           0.5385 |

## SHAP stability: donchian / tuning_metric=precision_at_coverage_n_trials=25

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0410 | 0.0177 |           0.9231 |
| price_return__ret_4              | 0.0236 | 0.0130 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0171 | 0.0110 |           0.9231 |
| trend_noise__hurst               | 0.0170 | 0.0092 |           0.9231 |
| signal__breakout_atr             | 0.0167 | 0.0096 |           0.9231 |
| classic__macd_hist_atr           | 0.0157 | 0.0096 |           0.9231 |
| strategy_state__mean_r_50        | 0.0154 | 0.0111 |           0.9231 |
| volume_flow__close_location      | 0.0130 | 0.0099 |           0.9231 |
| classic__bb_pct_b                | 0.0120 | 0.0071 |           0.9231 |
| signal__log_bars_since_signal    | 0.0099 | 0.0090 |           0.9231 |
| trend_noise__variance_ratio_24   | 0.0090 | 0.0050 |           0.9231 |
| volatility__atr_ratio            | 0.0083 | 0.0048 |           0.9231 |
| signal__channel_width_atr        | 0.0077 | 0.0046 |           0.9231 |
| strategy_state__mean_r_20        | 0.0066 | 0.0061 |           0.9231 |
| volatility__garman_klass_24      | 0.0064 | 0.0031 |           0.9231 |

## SHAP stability: bb_rsi / tuning_metric=precision_at_coverage_n_trials=25

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0412 | 0.0359 |           1.0000 |
| strategy_state__mean_r_20        | 0.0272 | 0.0251 |           0.8462 |
| volume_flow__rel_volume_z        | 0.0207 | 0.0236 |           0.7692 |
| signal__band_penetration         | 0.0138 | 0.0165 |           0.5385 |
| trend_noise__variance_ratio_24   | 0.0118 | 0.0154 |           0.5385 |
| volume_flow__amihud_rel          | 0.0109 | 0.0087 |           0.7692 |
| trend_noise__hurst               | 0.0105 | 0.0162 |           0.4615 |
| volatility__garman_klass_24      | 0.0102 | 0.0136 |           0.6154 |
| price_return__ret_72             | 0.0094 | 0.0153 |           0.4615 |
| price_return__dist_sma200_atr    | 0.0092 | 0.0099 |           0.6154 |
| volatility__vol_ratio            | 0.0087 | 0.0099 |           0.6154 |
| volume_flow__taker_buy_ratio     | 0.0076 | 0.0110 |           0.4615 |
| cross_asset__mkt_atr_pct         | 0.0069 | 0.0176 |           0.2308 |
| classic__macd_hist_atr           | 0.0068 | 0.0140 |           0.3077 |
| cross_asset__mkt_ret             | 0.0068 | 0.0117 |           0.3846 |

## SHAP stability: donchian / tuning_metric=precision_at_coverage_n_trials=100

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0418 | 0.0152 |           1.0000 |
| price_return__ret_4              | 0.0243 | 0.0134 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0161 | 0.0097 |           1.0000 |
| classic__macd_hist_atr           | 0.0152 | 0.0106 |           1.0000 |
| trend_noise__hurst               | 0.0150 | 0.0089 |           1.0000 |
| signal__breakout_atr             | 0.0145 | 0.0088 |           1.0000 |
| strategy_state__mean_r_50        | 0.0141 | 0.0103 |           0.9231 |
| volume_flow__close_location      | 0.0125 | 0.0093 |           1.0000 |
| classic__bb_pct_b                | 0.0116 | 0.0073 |           0.9231 |
| signal__log_bars_since_signal    | 0.0094 | 0.0077 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0078 | 0.0043 |           1.0000 |
| signal__channel_width_atr        | 0.0070 | 0.0045 |           0.9231 |
| calendar__hour_cos               | 0.0067 | 0.0052 |           1.0000 |
| volatility__atr_ratio            | 0.0066 | 0.0039 |           1.0000 |
| classic__bb_bandwidth            | 0.0057 | 0.0059 |           1.0000 |

## SHAP stability: bb_rsi / tuning_metric=precision_at_coverage_n_trials=100

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0475 | 0.0471 |           0.9231 |
| strategy_state__mean_r_20        | 0.0285 | 0.0200 |           0.9231 |
| volume_flow__rel_volume_z        | 0.0254 | 0.0216 |           0.9231 |
| trend_noise__hurst               | 0.0172 | 0.0088 |           0.8462 |
| signal__band_penetration         | 0.0161 | 0.0161 |           0.8462 |
| volume_flow__amihud_rel          | 0.0129 | 0.0133 |           0.7692 |
| trend_noise__variance_ratio_24   | 0.0127 | 0.0139 |           0.6923 |
| volatility__garman_klass_24      | 0.0117 | 0.0097 |           0.7692 |
| price_return__ret_72             | 0.0115 | 0.0194 |           0.5385 |
| price_return__dist_sma200_atr    | 0.0100 | 0.0145 |           0.6154 |
| cross_asset__mkt_vol_ratio       | 0.0095 | 0.0142 |           0.7692 |
| trend_noise__adx                 | 0.0091 | 0.0114 |           0.7692 |
| volatility__vol_ratio            | 0.0087 | 0.0080 |           0.8462 |
| volume_flow__close_location      | 0.0081 | 0.0093 |           0.6923 |
| strategy_state__win_rate_20      | 0.0076 | 0.0064 |           0.6923 |

## SHAP stability: donchian / tuning_metric=precision_at_coverage_n_trials=300

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0456 | 0.0195 |           1.0000 |
| price_return__ret_4              | 0.0268 | 0.0146 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0191 | 0.0113 |           1.0000 |
| classic__macd_hist_atr           | 0.0177 | 0.0112 |           1.0000 |
| signal__breakout_atr             | 0.0174 | 0.0101 |           1.0000 |
| strategy_state__mean_r_50        | 0.0169 | 0.0140 |           0.9231 |
| trend_noise__hurst               | 0.0164 | 0.0102 |           1.0000 |
| volume_flow__close_location      | 0.0155 | 0.0129 |           1.0000 |
| classic__bb_pct_b                | 0.0130 | 0.0090 |           0.9231 |
| signal__log_bars_since_signal    | 0.0109 | 0.0083 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0088 | 0.0058 |           0.9231 |
| signal__channel_width_atr        | 0.0076 | 0.0045 |           0.9231 |
| trend_noise__efficiency_ratio_72 | 0.0074 | 0.0091 |           0.9231 |
| volatility__atr_ratio            | 0.0074 | 0.0049 |           0.9231 |
| volatility__garman_klass_24      | 0.0073 | 0.0044 |           0.9231 |

## SHAP stability: bb_rsi / tuning_metric=precision_at_coverage_n_trials=300

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0475 | 0.0471 |           0.9231 |
| strategy_state__mean_r_20        | 0.0285 | 0.0200 |           0.9231 |
| volume_flow__rel_volume_z        | 0.0254 | 0.0216 |           0.9231 |
| trend_noise__hurst               | 0.0172 | 0.0088 |           0.8462 |
| signal__band_penetration         | 0.0161 | 0.0161 |           0.8462 |
| volume_flow__amihud_rel          | 0.0129 | 0.0133 |           0.7692 |
| trend_noise__variance_ratio_24   | 0.0127 | 0.0139 |           0.6923 |
| volatility__garman_klass_24      | 0.0117 | 0.0097 |           0.7692 |
| price_return__ret_72             | 0.0115 | 0.0194 |           0.5385 |
| price_return__dist_sma200_atr    | 0.0100 | 0.0145 |           0.6154 |
| cross_asset__mkt_vol_ratio       | 0.0095 | 0.0142 |           0.7692 |
| trend_noise__adx                 | 0.0091 | 0.0114 |           0.7692 |
| volatility__vol_ratio            | 0.0087 | 0.0080 |           0.8462 |
| volume_flow__close_location      | 0.0081 | 0.0093 |           0.6923 |
| strategy_state__win_rate_20      | 0.0076 | 0.0064 |           0.6923 |
