# e2_feature_groups

Cumulative feature groups: classic indicators, then volatility and trend/noise, then volume and flow, then strategy state, then everything. SHAP per strategy shows what the model uses.

Expectancy in R per trade; differences are ML minus unfiltered with stationary-bootstrap intervals; random percentile places the ML filter in the distribution of random filters at equal coverage; controls (permutation, feature shift) should show AUC near 0.5 or a drop.

## Results

|                         |   ('donchian', 'g1_classic') |   ('bb_rsi', 'g1_classic') |   ('donchian', 'g2_vol_trend') |   ('bb_rsi', 'g2_vol_trend') |   ('donchian', 'g3_volume') |   ('bb_rsi', 'g3_volume') |   ('donchian', 'g4_state') |   ('bb_rsi', 'g4_state') |   ('donchian', 'g5_all') |   ('bb_rsi', 'g5_all') |
|:------------------------|-----------------------------:|---------------------------:|-------------------------------:|-----------------------------:|----------------------------:|--------------------------:|---------------------------:|-------------------------:|-------------------------:|-----------------------:|
| coverage                |                        0.757 |                      0.826 |                          0.636 |                        0.662 |                       0.688 |                     0.798 |                      0.677 |                    0.705 |                    0.689 |                  0.683 |
| unfiltered_expectancy_r |                       -0.108 |                     -0.165 |                         -0.108 |                       -0.165 |                      -0.108 |                    -0.165 |                     -0.108 |                   -0.165 |                   -0.108 |                 -0.165 |
| ml_expectancy_r         |                       -0.091 |                     -0.168 |                         -0.076 |                       -0.119 |                      -0.073 |                    -0.137 |                     -0.065 |                   -0.135 |                   -0.078 |                 -0.138 |
| expectancy_diff         |                        0.017 |                     -0.003 |                          0.031 |                        0.047 |                       0.035 |                     0.028 |                      0.043 |                    0.030 |                    0.030 |                  0.027 |
| expectancy_diff_low     |                       -0.006 |                     -0.021 |                          0.004 |                        0.017 |                       0.014 |                     0.009 |                      0.024 |                    0.003 |                    0.013 |                 -0.000 |
| expectancy_diff_high    |                        0.040 |                      0.015 |                          0.060 |                        0.078 |                       0.058 |                     0.048 |                      0.062 |                    0.058 |                    0.047 |                  0.058 |
| random_percentile       |                       98.000 |                     33.400 |                         99.900 |                      100.000 |                     100.000 |                   100.000 |                    100.000 |                   99.500 |                   99.900 |                 98.200 |
| rule_expectancy_r       |                       -0.115 |                     -0.151 |                         -0.115 |                       -0.151 |                      -0.115 |                    -0.151 |                     -0.115 |                   -0.151 |                   -0.115 |                 -0.151 |
| expectancy_diff_2x      |                        0.012 |                     -0.001 |                          0.029 |                        0.049 |                       0.033 |                     0.028 |                      0.043 |                    0.033 |                    0.032 |                  0.031 |
| unfiltered_sharpe       |                       -3.021 |                     -3.501 |                         -3.021 |                       -3.501 |                      -3.021 |                    -3.501 |                     -3.021 |                   -3.501 |                   -3.021 |                 -3.501 |
| ml_sharpe               |                       -2.282 |                     -3.242 |                         -1.765 |                       -2.235 |                      -1.714 |                    -2.704 |                     -1.537 |                   -2.503 |                   -1.906 |                 -2.583 |
| ml_max_drawdown         |                        1.645 |                      2.212 |                          1.170 |                        1.250 |                       1.230 |                     1.744 |                      1.133 |                    1.527 |                    1.307 |                  1.510 |
| unfiltered_max_drawdown |                        2.533 |                      2.627 |                          2.533 |                        2.627 |                       2.533 |                     2.627 |                      2.533 |                    2.627 |                    2.533 |                  2.627 |
| cal_auc                 |                        0.529 |                      0.509 |                          0.521 |                        0.534 |                       0.526 |                     0.523 |                      0.530 |                    0.525 |                    0.527 |                  0.512 |
| cal_log_loss            |                        0.719 |                      0.729 |                          0.711 |                        0.716 |                       0.716 |                     0.745 |                      0.709 |                    0.724 |                    0.711 |                  0.713 |
| ece                     |                        0.018 |                      0.032 |                          0.025 |                        0.036 |                       0.038 |                     0.041 |                      0.028 |                    0.042 |                    0.038 |                  0.047 |
| permutation_auc         |                        0.518 |                      0.526 |                          0.511 |                        0.516 |                       0.504 |                     0.516 |                      0.487 |                    0.520 |                    0.508 |                  0.531 |
| feature_shift_auc       |                        0.508 |                      0.499 |                          0.517 |                        0.519 |                       0.516 |                     0.525 |                      0.521 |                    0.509 |                    0.519 |                  0.518 |
| deflated_sharpe         |                        0.000 |                      0.000 |                          0.000 |                        0.000 |                       0.000 |                     0.000 |                      0.000 |                    0.000 |                    0.000 |                  0.000 |
| n_trials                |                      100.000 |                    100.000 |                        100.000 |                      100.000 |                     100.000 |                   100.000 |                    100.000 |                  100.000 |                  100.000 |                100.000 |

## Pre-registered criteria

|                              | expectancy_lift   | beats_random   | drawdown_ok   | holds_at_2x_costs   | cpcv_paths   | calibrated   |
|:-----------------------------|:------------------|:---------------|:--------------|:--------------------|:-------------|:-------------|
| ('donchian', 'g1_classic')   | FAIL              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'g1_classic')     | FAIL              | FAIL           | pass          | FAIL                | n/a          | pass         |
| ('donchian', 'g2_vol_trend') | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'g2_vol_trend')   | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'g3_volume')    | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'g3_volume')      | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'g4_state')     | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'g4_state')       | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('donchian', 'g5_all')       | pass              | pass           | pass          | pass                | n/a          | pass         |
| ('bb_rsi', 'g5_all')         | FAIL              | pass           | pass          | pass                | n/a          | pass         |

## Per-scope statistics

| scope    |   variants |   total_trials |   pbo |
|:---------|-----------:|---------------:|------:|
| bb_rsi   |      5.000 |       1000.000 | 0.166 |
| donchian |      5.000 |       1000.000 | 0.340 |

## SHAP stability: donchian / g1_classic

|                        |   mean |    std |   positive_share |
|:-----------------------|-------:|-------:|-----------------:|
| classic__macd_hist_atr | 0.0450 | 0.0305 |           1.0000 |
| classic__bb_pct_b      | 0.0390 | 0.0310 |           0.8462 |
| classic__stoch_d       | 0.0337 | 0.0374 |           0.8462 |
| classic__bb_bandwidth  | 0.0305 | 0.0258 |           1.0000 |
| classic__rsi           | 0.0232 | 0.0311 |           0.7692 |
| classic__stoch_k       | 0.0160 | 0.0143 |           0.8462 |
| side__side             | 0.0000 | 0.0000 |           0.0000 |

## SHAP stability: bb_rsi / g1_classic

|                        |   mean |    std |   positive_share |
|:-----------------------|-------:|-------:|-----------------:|
| classic__macd_hist_atr | 0.0368 | 0.0328 |           0.9231 |
| classic__bb_pct_b      | 0.0252 | 0.0296 |           0.6154 |
| classic__bb_bandwidth  | 0.0181 | 0.0282 |           0.6154 |
| classic__stoch_k       | 0.0147 | 0.0185 |           0.6154 |
| classic__stoch_d       | 0.0111 | 0.0146 |           0.6154 |
| classic__rsi           | 0.0081 | 0.0083 |           0.6154 |
| side__side             | 0.0000 | 0.0000 |           0.0000 |

## SHAP stability: donchian / g2_vol_trend

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| classic__macd_hist_atr           | 0.0338 | 0.0295 |           1.0000 |
| classic__bb_pct_b                | 0.0324 | 0.0223 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0273 | 0.0317 |           0.8462 |
| trend_noise__hurst               | 0.0224 | 0.0231 |           0.8462 |
| classic__stoch_d                 | 0.0202 | 0.0222 |           0.8462 |
| volatility__atr_ratio            | 0.0197 | 0.0248 |           0.9231 |
| trend_noise__variance_ratio_24   | 0.0171 | 0.0129 |           0.9231 |
| trend_noise__efficiency_ratio_72 | 0.0169 | 0.0206 |           0.8462 |
| classic__rsi                     | 0.0110 | 0.0108 |           0.9231 |
| volatility__vol_ratio            | 0.0108 | 0.0162 |           0.7692 |
| classic__bb_bandwidth            | 0.0089 | 0.0132 |           0.8462 |
| volatility__garman_klass_24      | 0.0079 | 0.0119 |           0.6923 |
| trend_noise__adx                 | 0.0072 | 0.0065 |           0.7692 |
| classic__stoch_k                 | 0.0055 | 0.0058 |           0.6923 |
| volatility__parkinson_168        | 0.0054 | 0.0054 |           0.6923 |

## SHAP stability: bb_rsi / g2_vol_trend

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0654 | 0.0450 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0398 | 0.0259 |           0.9231 |
| trend_noise__hurst               | 0.0320 | 0.0262 |           0.8462 |
| volatility__atr_ratio            | 0.0290 | 0.0253 |           0.8462 |
| classic__macd_hist_atr           | 0.0278 | 0.0306 |           0.6923 |
| volatility__vol_ratio            | 0.0228 | 0.0185 |           0.7692 |
| volatility__garman_klass_24      | 0.0191 | 0.0193 |           0.8462 |
| classic__bb_pct_b                | 0.0185 | 0.0211 |           0.7692 |
| volatility__parkinson_24         | 0.0179 | 0.0142 |           0.7692 |
| volatility__parkinson_168        | 0.0174 | 0.0159 |           0.8462 |
| trend_noise__adx                 | 0.0159 | 0.0229 |           0.5385 |
| volatility__atr_pct              | 0.0149 | 0.0173 |           0.7692 |
| classic__rsi                     | 0.0137 | 0.0146 |           0.6923 |
| classic__bb_bandwidth            | 0.0134 | 0.0202 |           0.7692 |
| trend_noise__efficiency_ratio_72 | 0.0080 | 0.0098 |           0.6154 |

## SHAP stability: donchian / g3_volume

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0544 | 0.0372 |           1.0000 |
| classic__macd_hist_atr           | 0.0309 | 0.0278 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0278 | 0.0354 |           0.9231 |
| volume_flow__close_location      | 0.0263 | 0.0304 |           1.0000 |
| classic__bb_pct_b                | 0.0231 | 0.0157 |           1.0000 |
| trend_noise__hurst               | 0.0207 | 0.0183 |           1.0000 |
| volatility__atr_ratio            | 0.0196 | 0.0238 |           1.0000 |
| volume_flow__taker_buy_ratio     | 0.0151 | 0.0185 |           0.9231 |
| classic__stoch_d                 | 0.0146 | 0.0183 |           0.9231 |
| trend_noise__variance_ratio_24   | 0.0134 | 0.0086 |           0.8462 |
| trend_noise__efficiency_ratio_72 | 0.0117 | 0.0178 |           1.0000 |
| classic__bb_bandwidth            | 0.0096 | 0.0107 |           1.0000 |
| volume_flow__taker_buy_ratio_24  | 0.0093 | 0.0116 |           1.0000 |
| trend_noise__adx                 | 0.0086 | 0.0072 |           0.9231 |
| classic__rsi                     | 0.0079 | 0.0068 |           0.9231 |

## SHAP stability: bb_rsi / g3_volume

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0392 | 0.0312 |           0.7692 |
| volume_flow__rel_volume_z        | 0.0335 | 0.0288 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0188 | 0.0173 |           1.0000 |
| trend_noise__hurst               | 0.0166 | 0.0143 |           0.8462 |
| volume_flow__amihud_rel          | 0.0164 | 0.0156 |           0.8462 |
| classic__macd_hist_atr           | 0.0149 | 0.0217 |           0.6923 |
| volatility__garman_klass_24      | 0.0140 | 0.0129 |           0.8462 |
| volatility__vol_ratio            | 0.0116 | 0.0126 |           0.6923 |
| trend_noise__adx                 | 0.0111 | 0.0101 |           0.7692 |
| volume_flow__taker_buy_ratio     | 0.0099 | 0.0107 |           0.7692 |
| trend_noise__efficiency_ratio_72 | 0.0092 | 0.0110 |           0.8462 |
| volatility__atr_ratio            | 0.0081 | 0.0080 |           0.8462 |
| volume_flow__close_location      | 0.0075 | 0.0073 |           0.6923 |
| volatility__parkinson_24         | 0.0067 | 0.0062 |           0.8462 |
| classic__bb_pct_b                | 0.0061 | 0.0067 |           0.7692 |

## SHAP stability: donchian / g4_state

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0501 | 0.0308 |           1.0000 |
| classic__macd_hist_atr           | 0.0270 | 0.0238 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0266 | 0.0314 |           1.0000 |
| volume_flow__close_location      | 0.0237 | 0.0276 |           1.0000 |
| classic__bb_pct_b                | 0.0216 | 0.0144 |           1.0000 |
| trend_noise__hurst               | 0.0206 | 0.0170 |           1.0000 |
| strategy_state__mean_r_50        | 0.0173 | 0.0144 |           0.9231 |
| volatility__atr_ratio            | 0.0163 | 0.0210 |           1.0000 |
| trend_noise__efficiency_ratio_72 | 0.0122 | 0.0161 |           1.0000 |
| volume_flow__taker_buy_ratio     | 0.0117 | 0.0161 |           1.0000 |
| strategy_state__mean_r_20        | 0.0117 | 0.0100 |           0.9231 |
| classic__stoch_d                 | 0.0114 | 0.0136 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0100 | 0.0053 |           1.0000 |
| trend_noise__adx                 | 0.0083 | 0.0083 |           1.0000 |
| volume_flow__taker_buy_ratio_24  | 0.0076 | 0.0100 |           1.0000 |

## SHAP stability: bb_rsi / g4_state

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0316 | 0.0257 |           1.0000 |
| strategy_state__mean_r_20        | 0.0316 | 0.0205 |           0.9231 |
| volume_flow__rel_volume_z        | 0.0301 | 0.0244 |           0.9231 |
| trend_noise__variance_ratio_24   | 0.0263 | 0.0221 |           0.7692 |
| volatility__vol_ratio            | 0.0175 | 0.0148 |           0.6923 |
| volatility__parkinson_24         | 0.0163 | 0.0098 |           0.9231 |
| trend_noise__hurst               | 0.0152 | 0.0176 |           0.5385 |
| volume_flow__amihud_rel          | 0.0119 | 0.0154 |           0.5385 |
| classic__macd_hist_atr           | 0.0109 | 0.0151 |           0.4615 |
| volume_flow__taker_buy_ratio     | 0.0090 | 0.0130 |           0.5385 |
| volatility__atr_ratio            | 0.0088 | 0.0092 |           0.6923 |
| strategy_state__mean_r_50        | 0.0088 | 0.0133 |           0.5385 |
| trend_noise__adx                 | 0.0088 | 0.0109 |           0.6154 |
| trend_noise__efficiency_ratio_72 | 0.0086 | 0.0102 |           0.6923 |
| volume_flow__close_location      | 0.0084 | 0.0115 |           0.5385 |

## SHAP stability: donchian / g5_all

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

## SHAP stability: bb_rsi / g5_all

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
