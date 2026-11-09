# e1_model_family

Base rate vs L1 logistic vs random forest vs LightGBM vs small MLP on identical features, folds and decision rule. Settles whether to continue and which model E2-E5 use.

Expectancy in R per trade; differences are ML minus unfiltered with stationary-bootstrap intervals; random percentile places the ML filter in the distribution of random filters at equal coverage; controls (permutation, feature shift) should show AUC near 0.5 or a drop.

## Results

|                         |   ('donchian', 'base_rate') |   ('bb_rsi', 'base_rate') |   ('donchian', 'logreg_l1') |   ('bb_rsi', 'logreg_l1') |   ('donchian', 'random_forest') |   ('bb_rsi', 'random_forest') |   ('donchian', 'lightgbm') |   ('bb_rsi', 'lightgbm') |   ('donchian', 'mlp') |   ('bb_rsi', 'mlp') |
|:------------------------|----------------------------:|--------------------------:|----------------------------:|--------------------------:|--------------------------------:|------------------------------:|---------------------------:|-------------------------:|----------------------:|--------------------:|
| coverage                |                       1.000 |                     1.000 |                       1.000 |                     1.000 |                           0.644 |                         0.620 |                      0.689 |                    0.683 |                 0.713 |               0.750 |
| unfiltered_expectancy_r |                      -0.108 |                    -0.165 |                      -0.108 |                    -0.165 |                          -0.108 |                        -0.165 |                     -0.108 |                   -0.165 |                -0.108 |              -0.165 |
| ml_expectancy_r         |                      -0.108 |                    -0.165 |                      -0.108 |                    -0.165 |                          -0.054 |                        -0.122 |                     -0.078 |                   -0.138 |                -0.060 |              -0.152 |
| expectancy_diff         |                       0.000 |                     0.000 |                       0.000 |                     0.000 |                           0.053 |                         0.043 |                      0.030 |                    0.027 |                 0.047 |               0.014 |
| expectancy_diff_low     |                       0.000 |                     0.000 |                       0.000 |                     0.000 |                           0.031 |                         0.012 |                      0.013 |                   -0.000 |                 0.024 |              -0.006 |
| expectancy_diff_high    |                       0.000 |                     0.000 |                       0.000 |                     0.000 |                           0.080 |                         0.077 |                      0.047 |                    0.058 |                 0.072 |               0.036 |
| random_percentile       |                     100.000 |                    50.000 |                     100.000 |                    50.000 |                         100.000 |                       100.000 |                     99.900 |                   98.200 |               100.000 |              90.600 |
| rule_expectancy_r       |                      -0.115 |                    -0.151 |                      -0.115 |                    -0.151 |                          -0.115 |                        -0.151 |                     -0.115 |                   -0.151 |                -0.115 |              -0.151 |
| expectancy_diff_2x      |                       0.000 |                     0.000 |                       0.000 |                     0.000 |                           0.054 |                         0.045 |                      0.032 |                    0.031 |                 0.048 |               0.017 |
| unfiltered_sharpe       |                      -3.021 |                    -3.501 |                      -3.021 |                    -3.501 |                          -3.021 |                        -3.501 |                     -3.021 |                   -3.501 |                -3.021 |              -3.501 |
| ml_sharpe               |                      -3.021 |                    -3.501 |                      -3.021 |                    -3.501 |                          -1.296 |                        -2.148 |                     -1.906 |                   -2.583 |                -1.501 |              -2.764 |
| ml_max_drawdown         |                       2.533 |                     2.627 |                       2.533 |                     2.627 |                           0.997 |                         1.216 |                      1.307 |                    1.510 |                 1.055 |               1.809 |
| unfiltered_max_drawdown |                       2.533 |                     2.627 |                       2.533 |                     2.627 |                           2.533 |                         2.627 |                      2.533 |                    2.627 |                 2.533 |               2.627 |
| cal_auc                 |                       0.497 |                     0.510 |                       0.497 |                     0.510 |                           0.534 |                         0.527 |                      0.527 |                    0.512 |                 0.528 |               0.512 |
| cal_log_loss            |                       0.693 |                     0.693 |                       0.693 |                     0.693 |                           0.704 |                         0.715 |                      0.711 |                    0.713 |                 0.721 |               0.766 |
| ece                     |                       0.014 |                     0.002 |                       0.014 |                     0.002 |                           0.023 |                         0.040 |                      0.038 |                    0.047 |                 0.039 |               0.026 |
| permutation_auc         |                       0.504 |                     0.510 |                       0.504 |                     0.510 |                           0.516 |                         0.515 |                      0.508 |                    0.531 |                 0.508 |               0.493 |
| feature_shift_auc       |                       0.497 |                     0.510 |                       0.497 |                     0.510 |                           0.515 |                         0.530 |                      0.519 |                    0.518 |                 0.511 |               0.509 |
| cpcv_path_share         |                       0.400 |                     0.600 |                       0.400 |                     0.500 |                           1.000 |                         1.000 |                      1.000 |                    1.000 |                 1.000 |               1.000 |
| deflated_sharpe         |                       0.000 |                     0.000 |                       0.000 |                     0.000 |                           0.000 |                         0.000 |                      0.000 |                    0.000 |                 0.000 |               0.000 |
| n_trials                |                       1.000 |                     1.000 |                     100.000 |                   100.000 |                         100.000 |                       100.000 |                    100.000 |                  100.000 |               100.000 |             100.000 |

## Pre-registered criteria

|                               | expectancy_lift   | beats_random   | drawdown_ok   | holds_at_2x_costs   | cpcv_paths   | calibrated   |
|:------------------------------|:------------------|:---------------|:--------------|:--------------------|:-------------|:-------------|
| ('donchian', 'base_rate')     | FAIL              | pass           | pass          | FAIL                | FAIL         | pass         |
| ('bb_rsi', 'base_rate')       | FAIL              | FAIL           | pass          | FAIL                | FAIL         | pass         |
| ('donchian', 'logreg_l1')     | FAIL              | pass           | pass          | FAIL                | FAIL         | pass         |
| ('bb_rsi', 'logreg_l1')       | FAIL              | FAIL           | pass          | FAIL                | FAIL         | pass         |
| ('donchian', 'random_forest') | pass              | pass           | pass          | pass                | pass         | pass         |
| ('bb_rsi', 'random_forest')   | pass              | pass           | pass          | pass                | pass         | pass         |
| ('donchian', 'lightgbm')      | pass              | pass           | pass          | pass                | pass         | pass         |
| ('bb_rsi', 'lightgbm')        | FAIL              | pass           | pass          | pass                | pass         | pass         |
| ('donchian', 'mlp')           | pass              | pass           | pass          | pass                | pass         | pass         |
| ('bb_rsi', 'mlp')             | FAIL              | FAIL           | pass          | pass                | pass         | pass         |

## Per-scope statistics

| scope    |   variants |   total_trials |   pbo |
|:---------|-----------:|---------------:|------:|
| bb_rsi   |      5.000 |        802.000 | 0.002 |
| donchian |      5.000 |        802.000 | 0.000 |

## SHAP stability: donchian / base_rate

|                                 |   mean |    std |   positive_share |
|:--------------------------------|-------:|-------:|-----------------:|
| price_return__ret_1             | 0.0000 | 0.0000 |           0.0000 |
| price_return__ret_4             | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__rel_volume_z       | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__taker_buy_ratio    | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__taker_buy_ratio_24 | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__amihud_rel         | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__close_location     | 0.0000 | 0.0000 |           0.0000 |
| signal__breakout_atr            | 0.0000 | 0.0000 |           0.0000 |
| signal__channel_width_atr       | 0.0000 | 0.0000 |           0.0000 |
| signal__log_bars_since_signal   | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__win_rate_20     | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__mean_r_20       | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__win_rate_50     | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__mean_r_50       | 0.0000 | 0.0000 |           0.0000 |
| calendar__hour_sin              | 0.0000 | 0.0000 |           0.0000 |

## SHAP stability: bb_rsi / base_rate

|                                 |   mean |    std |   positive_share |
|:--------------------------------|-------:|-------:|-----------------:|
| price_return__ret_1             | 0.0000 | 0.0000 |           0.0000 |
| price_return__ret_4             | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__rel_volume_z       | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__taker_buy_ratio    | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__taker_buy_ratio_24 | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__amihud_rel         | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__close_location     | 0.0000 | 0.0000 |           0.0000 |
| signal__band_penetration        | 0.0000 | 0.0000 |           0.0000 |
| signal__rsi_extremity           | 0.0000 | 0.0000 |           0.0000 |
| signal__log_bars_since_signal   | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__win_rate_20     | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__mean_r_20       | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__win_rate_50     | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__mean_r_50       | 0.0000 | 0.0000 |           0.0000 |
| calendar__hour_sin              | 0.0000 | 0.0000 |           0.0000 |

## SHAP stability: donchian / logreg_l1

|                                 |   mean |    std |   positive_share |
|:--------------------------------|-------:|-------:|-----------------:|
| price_return__ret_1             | 0.0000 | 0.0000 |           0.0000 |
| price_return__ret_4             | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__rel_volume_z       | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__taker_buy_ratio    | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__taker_buy_ratio_24 | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__amihud_rel         | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__close_location     | 0.0000 | 0.0000 |           0.0000 |
| signal__breakout_atr            | 0.0000 | 0.0000 |           0.0000 |
| signal__channel_width_atr       | 0.0000 | 0.0000 |           0.0000 |
| signal__log_bars_since_signal   | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__win_rate_20     | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__mean_r_20       | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__win_rate_50     | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__mean_r_50       | 0.0000 | 0.0000 |           0.0000 |
| calendar__hour_sin              | 0.0000 | 0.0000 |           0.0000 |

## SHAP stability: bb_rsi / logreg_l1

|                                 |   mean |    std |   positive_share |
|:--------------------------------|-------:|-------:|-----------------:|
| price_return__ret_1             | 0.0000 | 0.0000 |           0.0000 |
| price_return__ret_4             | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__rel_volume_z       | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__taker_buy_ratio    | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__taker_buy_ratio_24 | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__amihud_rel         | 0.0000 | 0.0000 |           0.0000 |
| volume_flow__close_location     | 0.0000 | 0.0000 |           0.0000 |
| signal__band_penetration        | 0.0000 | 0.0000 |           0.0000 |
| signal__rsi_extremity           | 0.0000 | 0.0000 |           0.0000 |
| signal__log_bars_since_signal   | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__win_rate_20     | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__mean_r_20       | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__win_rate_50     | 0.0000 | 0.0000 |           0.0000 |
| strategy_state__mean_r_50       | 0.0000 | 0.0000 |           0.0000 |
| calendar__hour_sin              | 0.0000 | 0.0000 |           0.0000 |

## SHAP stability: donchian / random_forest

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0108 | 0.0028 |           1.0000 |
| price_return__ret_4              | 0.0070 | 0.0013 |           1.0000 |
| trend_noise__hurst               | 0.0062 | 0.0017 |           1.0000 |
| signal__breakout_atr             | 0.0056 | 0.0013 |           1.0000 |
| classic__bb_pct_b                | 0.0051 | 0.0010 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0051 | 0.0015 |           1.0000 |
| strategy_state__mean_r_50        | 0.0048 | 0.0023 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0047 | 0.0014 |           1.0000 |
| classic__macd_hist_atr           | 0.0045 | 0.0014 |           1.0000 |
| volume_flow__close_location      | 0.0041 | 0.0008 |           1.0000 |
| signal__channel_width_atr        | 0.0037 | 0.0011 |           1.0000 |
| signal__log_bars_since_signal    | 0.0037 | 0.0018 |           1.0000 |
| cross_asset__mkt_vol_ratio       | 0.0030 | 0.0015 |           1.0000 |
| strategy_state__mean_r_20        | 0.0029 | 0.0010 |           1.0000 |
| trend_noise__adx                 | 0.0029 | 0.0010 |           1.0000 |

## SHAP stability: bb_rsi / random_forest

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| trend_noise__efficiency_ratio_24 | 0.0105 | 0.0030 |           1.0000 |
| volume_flow__rel_volume_z        | 0.0086 | 0.0032 |           1.0000 |
| strategy_state__mean_r_20        | 0.0081 | 0.0027 |           1.0000 |
| trend_noise__hurst               | 0.0064 | 0.0026 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0062 | 0.0033 |           1.0000 |
| signal__band_penetration         | 0.0059 | 0.0020 |           1.0000 |
| trend_noise__adx                 | 0.0048 | 0.0017 |           1.0000 |
| cross_asset__mkt_vol_ratio       | 0.0039 | 0.0022 |           1.0000 |
| volatility__garman_klass_24      | 0.0036 | 0.0015 |           1.0000 |
| volatility__parkinson_168        | 0.0036 | 0.0018 |           1.0000 |
| volatility__vol_ratio            | 0.0034 | 0.0018 |           1.0000 |
| classic__macd_hist_atr           | 0.0032 | 0.0013 |           1.0000 |
| volume_flow__amihud_rel          | 0.0026 | 0.0022 |           1.0000 |
| strategy_state__win_rate_20      | 0.0026 | 0.0013 |           1.0000 |
| volatility__parkinson_24         | 0.0024 | 0.0012 |           1.0000 |

## SHAP stability: donchian / lightgbm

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

## SHAP stability: bb_rsi / lightgbm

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

## SHAP stability: donchian / mlp

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__rel_volume_z        | 0.0083 | 0.0047 |           1.0000 |
| volume_flow__close_location      | 0.0061 | 0.0059 |           1.0000 |
| trend_noise__hurst               | 0.0059 | 0.0027 |           1.0000 |
| side__side                       | 0.0055 | 0.0031 |           1.0000 |
| signal__breakout_atr             | 0.0053 | 0.0027 |           1.0000 |
| trend_noise__efficiency_ratio_72 | 0.0043 | 0.0039 |           1.0000 |
| cross_asset__mkt_vol_ratio       | 0.0043 | 0.0027 |           1.0000 |
| signal__log_bars_since_signal    | 0.0042 | 0.0037 |           1.0000 |
| trend_noise__adx                 | 0.0041 | 0.0033 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0038 | 0.0018 |           1.0000 |
| strategy_state__win_rate_50      | 0.0037 | 0.0026 |           1.0000 |
| volume_flow__taker_buy_ratio_24  | 0.0035 | 0.0031 |           1.0000 |
| classic__rsi                     | 0.0034 | 0.0030 |           1.0000 |
| signal__channel_width_atr        | 0.0032 | 0.0024 |           1.0000 |
| price_return__dist_sma50_atr     | 0.0031 | 0.0014 |           1.0000 |

## SHAP stability: bb_rsi / mlp

|                                  |   mean |    std |   positive_share |
|:---------------------------------|-------:|-------:|-----------------:|
| volume_flow__taker_buy_ratio_24  | 0.0039 | 0.0039 |           1.0000 |
| volatility__vol_ratio            | 0.0035 | 0.0031 |           1.0000 |
| trend_noise__hurst               | 0.0031 | 0.0027 |           1.0000 |
| calendar__dow_cos                | 0.0029 | 0.0026 |           1.0000 |
| trend_noise__efficiency_ratio_24 | 0.0024 | 0.0031 |           1.0000 |
| strategy_state__win_rate_20      | 0.0024 | 0.0020 |           1.0000 |
| classic__stoch_k                 | 0.0023 | 0.0018 |           1.0000 |
| price_return__dist_sma50_atr     | 0.0021 | 0.0017 |           1.0000 |
| calendar__hour_sin               | 0.0020 | 0.0016 |           1.0000 |
| trend_noise__adx                 | 0.0020 | 0.0026 |           1.0000 |
| calendar__dow_sin                | 0.0020 | 0.0018 |           1.0000 |
| trend_noise__variance_ratio_24   | 0.0019 | 0.0019 |           1.0000 |
| classic__macd_hist_atr           | 0.0019 | 0.0017 |           1.0000 |
| price_return__dist_sma200_atr    | 0.0018 | 0.0028 |           1.0000 |
| trend_noise__efficiency_ratio_72 | 0.0018 | 0.0013 |           1.0000 |
