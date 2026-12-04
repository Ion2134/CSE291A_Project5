# Sweep results: test1-holdout

Pool: 5164 rows in 107 request groups, labels {'adversary': 424, 'agent': 425, 'none': 4315}.
Each cell is the **median** over all repeats, with (mean ± std).

| Model | Repeats | cause_macro_f1 | cause_accuracy | error_auroc | error_detection_f1 | false_alarm_rate | missed_error_rate | error_type_accuracy | correctness_brier | correctness_ece |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| majority | 2 | 0.300 (0.300 ± 0.000) | 0.817 (0.817 ± 0.000) | 0.500 (0.500 ± 0.000) | 0.000 (0.000 ± 0.000) | 0.000 (0.000 ± 0.000) | 1.000 (1.000 ± 0.000) | 0.000 (0.000 ± 0.000) | 0.183 (0.183 ± 0.000) | 0.183 (0.183 ± 0.000) |
| mlp | 2 | 0.756 (0.756 ± 0.037) | 0.883 (0.883 ± 0.023) | 0.903 (0.903 ± 0.011) | 0.693 (0.693 ± 0.042) | 0.075 (0.075 ± 0.034) | 0.296 (0.296 ± 0.016) | 0.668 (0.668 ± 0.014) | 0.086 (0.086 ± 0.016) | 0.022 (0.022 ± 0.003) |
| stacking | 2 | 0.736 (0.736 ± 0.021) | 0.869 (0.869 ± 0.017) | 0.900 (0.900 ± 0.016) | 0.664 (0.664 ± 0.015) | 0.107 (0.107 ± 0.009) | 0.265 (0.265 ± 0.004) | 0.685 (0.685 ± 0.002) | 0.102 (0.102 ± 0.002) | 0.060 (0.060 ± 0.043) |
| rules | 2 | 0.598 (0.598 ± 0.000) | 0.719 (0.719 ± 0.000) | 0.777 (0.777 ± 0.000) | 0.546 (0.546 ± 0.000) | 0.264 (0.264 ± 0.000) | 0.182 (0.182 ± 0.000) | 0.644 (0.644 ± 0.000) | 0.241 (0.241 ± 0.000) | 0.224 (0.224 ± 0.000) |
| rules_plus | 2 | 0.664 (0.664 ± 0.000) | 0.746 (0.746 ± 0.000) | 0.848 (0.848 ± 0.000) | 0.612 (0.612 ± 0.000) | 0.264 (0.264 ± 0.000) | 0.040 (0.040 ± 0.000) | 0.792 (0.792 ± 0.000) | 0.217 (0.217 ± 0.000) | 0.199 (0.199 ± 0.000) |
| knn | 2 | 0.701 (0.701 ± 0.039) | 0.832 (0.832 ± 0.030) | 0.851 (0.851 ± 0.030) | 0.635 (0.635 ± 0.056) | 0.141 (0.141 ± 0.035) | 0.244 (0.244 ± 0.026) | 0.714 (0.714 ± 0.010) | 0.112 (0.112 ± 0.021) | 0.097 (0.097 ± 0.006) |
| logreg_checks | 2 | 0.792 (0.792 ± 0.000) | 0.904 (0.904 ± 0.000) | 0.858 (0.858 ± 0.027) | 0.695 (0.695 ± 0.060) | 0.069 (0.069 ± 0.040) | 0.308 (0.308 ± 0.004) | 0.655 (0.655 ± 0.000) | 0.112 (0.112 ± 0.006) | 0.158 (0.158 ± 0.006) |
| logreg_memory | 2 | 0.857 (0.857 ± 0.001) | 0.935 (0.935 ± 0.000) | 0.955 (0.955 ± 0.006) | 0.797 (0.797 ± 0.062) | 0.069 (0.069 ± 0.040) | 0.138 (0.138 ± 0.006) | 0.828 (0.828 ± 0.002) | 0.059 (0.059 ± 0.005) | 0.098 (0.098 ± 0.014) |
| gbm_checks | 2 | 0.753 (0.753 ± 0.052) | 0.881 (0.881 ± 0.032) | 0.855 (0.855 ± 0.024) | 0.672 (0.672 ± 0.027) | 0.088 (0.088 ± 0.014) | 0.296 (0.296 ± 0.012) | 0.657 (0.657 ± 0.006) | 0.112 (0.112 ± 0.006) | 0.133 (0.133 ± 0.027) |
| gbm_memory | 2 | 0.815 (0.815 ± 0.054) | 0.911 (0.911 ± 0.032) | 0.961 (0.961 ± 0.003) | 0.770 (0.770 ± 0.029) | 0.088 (0.088 ± 0.014) | 0.128 (0.128 ± 0.016) | 0.825 (0.825 ± 0.002) | 0.059 (0.059 ± 0.005) | 0.069 (0.069 ± 0.007) |
| laya | 1 | 0.502 (0.502 ± 0.000) | 0.838 (0.838 ± 0.000) | 0.816 (0.816 ± 0.000) | 0.494 (0.494 ± 0.000) | 0.077 (0.077 ± 0.000) | 0.558 (0.558 ± 0.000) | 0.268 (0.268 ± 0.000) | 0.120 (0.120 ± 0.000) | 0.029 (0.029 ± 0.000) |

## Model vs model on the same repeats (median of first − second)

| First | Second | Metric | Repeats | Median diff | First better |
| --- | --- | --- | ---: | ---: | ---: |
| majority | mlp | cause_macro_f1 | 2 | -0.456 | 0% |
| majority | mlp | error_auroc | 2 | -0.403 | 0% |
| majority | mlp | false_alarm_rate | 2 | -0.075 | 100% |
| majority | stacking | cause_macro_f1 | 2 | -0.436 | 0% |
| majority | stacking | error_auroc | 2 | -0.400 | 0% |
| majority | stacking | false_alarm_rate | 2 | -0.107 | 100% |
| majority | rules | cause_macro_f1 | 2 | -0.298 | 0% |
| majority | rules | error_auroc | 2 | -0.277 | 0% |
| majority | rules | false_alarm_rate | 2 | -0.264 | 100% |
| majority | rules_plus | cause_macro_f1 | 2 | -0.364 | 0% |
| majority | rules_plus | error_auroc | 2 | -0.348 | 0% |
| majority | rules_plus | false_alarm_rate | 2 | -0.264 | 100% |
| majority | knn | cause_macro_f1 | 2 | -0.401 | 0% |
| majority | knn | error_auroc | 2 | -0.351 | 0% |
| majority | knn | false_alarm_rate | 2 | -0.141 | 100% |
| majority | logreg_checks | cause_macro_f1 | 2 | -0.492 | 0% |
| majority | logreg_checks | error_auroc | 2 | -0.358 | 0% |
| majority | logreg_checks | false_alarm_rate | 2 | -0.069 | 100% |
| majority | logreg_memory | cause_macro_f1 | 2 | -0.557 | 0% |
| majority | logreg_memory | error_auroc | 2 | -0.455 | 0% |
| majority | logreg_memory | false_alarm_rate | 2 | -0.069 | 100% |
| majority | gbm_checks | cause_macro_f1 | 2 | -0.454 | 0% |
| majority | gbm_checks | error_auroc | 2 | -0.355 | 0% |
| majority | gbm_checks | false_alarm_rate | 2 | -0.088 | 100% |
| majority | gbm_memory | cause_macro_f1 | 2 | -0.516 | 0% |
| majority | gbm_memory | error_auroc | 2 | -0.461 | 0% |
| majority | gbm_memory | false_alarm_rate | 2 | -0.088 | 100% |
| majority | laya | cause_macro_f1 | 1 | -0.202 | 0% |
| majority | laya | error_auroc | 1 | -0.316 | 0% |
| majority | laya | false_alarm_rate | 1 | -0.077 | 100% |
| mlp | stacking | cause_macro_f1 | 2 | +0.020 | 100% |
| mlp | stacking | error_auroc | 2 | +0.003 | 50% |
| mlp | stacking | false_alarm_rate | 2 | -0.033 | 100% |
| mlp | rules | cause_macro_f1 | 2 | +0.158 | 100% |
| mlp | rules | error_auroc | 2 | +0.126 | 100% |
| mlp | rules | false_alarm_rate | 2 | -0.189 | 100% |
| mlp | rules_plus | cause_macro_f1 | 2 | +0.092 | 100% |
| mlp | rules_plus | error_auroc | 2 | +0.055 | 100% |
| mlp | rules_plus | false_alarm_rate | 2 | -0.189 | 100% |
| mlp | knn | cause_macro_f1 | 2 | +0.055 | 100% |
| mlp | knn | error_auroc | 2 | +0.052 | 100% |
| mlp | knn | false_alarm_rate | 2 | -0.067 | 100% |
| mlp | logreg_checks | cause_macro_f1 | 2 | -0.036 | 0% |
| mlp | logreg_checks | error_auroc | 2 | +0.045 | 100% |
| mlp | logreg_checks | false_alarm_rate | 2 | +0.005 | 0% |
| mlp | logreg_memory | cause_macro_f1 | 2 | -0.101 | 0% |
| mlp | logreg_memory | error_auroc | 2 | -0.051 | 0% |
| mlp | logreg_memory | false_alarm_rate | 2 | +0.005 | 0% |
| mlp | gbm_checks | cause_macro_f1 | 2 | +0.002 | 50% |
| mlp | gbm_checks | error_auroc | 2 | +0.048 | 100% |
| mlp | gbm_checks | false_alarm_rate | 2 | -0.013 | 50% |
| mlp | gbm_memory | cause_macro_f1 | 2 | -0.059 | 0% |
| mlp | gbm_memory | error_auroc | 2 | -0.057 | 0% |
| mlp | gbm_memory | false_alarm_rate | 2 | -0.013 | 50% |
| mlp | laya | cause_macro_f1 | 1 | +0.280 | 100% |
| mlp | laya | error_auroc | 1 | +0.095 | 100% |
| mlp | laya | false_alarm_rate | 1 | -0.027 | 100% |
| stacking | rules | cause_macro_f1 | 2 | +0.138 | 100% |
| stacking | rules | error_auroc | 2 | +0.123 | 100% |
| stacking | rules | false_alarm_rate | 2 | -0.157 | 100% |
| stacking | rules_plus | cause_macro_f1 | 2 | +0.071 | 100% |
| stacking | rules_plus | error_auroc | 2 | +0.052 | 100% |
| stacking | rules_plus | false_alarm_rate | 2 | -0.157 | 100% |
| stacking | knn | cause_macro_f1 | 2 | +0.035 | 100% |
| stacking | knn | error_auroc | 2 | +0.049 | 100% |
| stacking | knn | false_alarm_rate | 2 | -0.034 | 100% |
| stacking | logreg_checks | cause_macro_f1 | 2 | -0.056 | 0% |
| stacking | logreg_checks | error_auroc | 2 | +0.042 | 100% |
| stacking | logreg_checks | false_alarm_rate | 2 | +0.038 | 0% |
| stacking | logreg_memory | cause_macro_f1 | 2 | -0.121 | 0% |
| stacking | logreg_memory | error_auroc | 2 | -0.054 | 0% |
| stacking | logreg_memory | false_alarm_rate | 2 | +0.038 | 0% |
| stacking | gbm_checks | cause_macro_f1 | 2 | -0.018 | 50% |
| stacking | gbm_checks | error_auroc | 2 | +0.045 | 100% |
| stacking | gbm_checks | false_alarm_rate | 2 | +0.019 | 0% |
| stacking | gbm_memory | cause_macro_f1 | 2 | -0.080 | 0% |
| stacking | gbm_memory | error_auroc | 2 | -0.060 | 0% |
| stacking | gbm_memory | false_alarm_rate | 2 | +0.019 | 0% |
| stacking | laya | cause_macro_f1 | 1 | +0.248 | 100% |
| stacking | laya | error_auroc | 1 | +0.096 | 100% |
| stacking | laya | false_alarm_rate | 1 | +0.024 | 0% |
| rules | rules_plus | cause_macro_f1 | 2 | -0.066 | 0% |
| rules | rules_plus | error_auroc | 2 | -0.071 | 0% |
| rules | rules_plus | false_alarm_rate | 2 | +0.000 | 0% |
| rules | knn | cause_macro_f1 | 2 | -0.103 | 0% |
| rules | knn | error_auroc | 2 | -0.074 | 0% |
| rules | knn | false_alarm_rate | 2 | +0.123 | 0% |
| rules | logreg_checks | cause_macro_f1 | 2 | -0.194 | 0% |
| rules | logreg_checks | error_auroc | 2 | -0.081 | 0% |
| rules | logreg_checks | false_alarm_rate | 2 | +0.195 | 0% |
| rules | logreg_memory | cause_macro_f1 | 2 | -0.259 | 0% |
| rules | logreg_memory | error_auroc | 2 | -0.178 | 0% |
| rules | logreg_memory | false_alarm_rate | 2 | +0.195 | 0% |
| rules | gbm_checks | cause_macro_f1 | 2 | -0.156 | 0% |
| rules | gbm_checks | error_auroc | 2 | -0.078 | 0% |
| rules | gbm_checks | false_alarm_rate | 2 | +0.176 | 0% |
| rules | gbm_memory | cause_macro_f1 | 2 | -0.218 | 0% |
| rules | gbm_memory | error_auroc | 2 | -0.184 | 0% |
| rules | gbm_memory | false_alarm_rate | 2 | +0.176 | 0% |
| rules | laya | cause_macro_f1 | 1 | +0.095 | 100% |
| rules | laya | error_auroc | 1 | -0.039 | 0% |
| rules | laya | false_alarm_rate | 1 | +0.187 | 0% |
| rules_plus | knn | cause_macro_f1 | 2 | -0.036 | 0% |
| rules_plus | knn | error_auroc | 2 | -0.003 | 50% |
| rules_plus | knn | false_alarm_rate | 2 | +0.123 | 0% |
| rules_plus | logreg_checks | cause_macro_f1 | 2 | -0.128 | 0% |
| rules_plus | logreg_checks | error_auroc | 2 | -0.010 | 50% |
| rules_plus | logreg_checks | false_alarm_rate | 2 | +0.195 | 0% |
| rules_plus | logreg_memory | cause_macro_f1 | 2 | -0.192 | 0% |
| rules_plus | logreg_memory | error_auroc | 2 | -0.106 | 0% |
| rules_plus | logreg_memory | false_alarm_rate | 2 | +0.195 | 0% |
| rules_plus | gbm_checks | cause_macro_f1 | 2 | -0.089 | 0% |
| rules_plus | gbm_checks | error_auroc | 2 | -0.007 | 50% |
| rules_plus | gbm_checks | false_alarm_rate | 2 | +0.176 | 0% |
| rules_plus | gbm_memory | cause_macro_f1 | 2 | -0.151 | 0% |
| rules_plus | gbm_memory | error_auroc | 2 | -0.112 | 0% |
| rules_plus | gbm_memory | false_alarm_rate | 2 | +0.176 | 0% |
| rules_plus | laya | cause_macro_f1 | 1 | +0.162 | 100% |
| rules_plus | laya | error_auroc | 1 | +0.032 | 100% |
| rules_plus | laya | false_alarm_rate | 1 | +0.187 | 0% |
| knn | logreg_checks | cause_macro_f1 | 2 | -0.092 | 0% |
| knn | logreg_checks | error_auroc | 2 | -0.007 | 0% |
| knn | logreg_checks | false_alarm_rate | 2 | +0.072 | 0% |
| knn | logreg_memory | cause_macro_f1 | 2 | -0.156 | 0% |
| knn | logreg_memory | error_auroc | 2 | -0.103 | 0% |
| knn | logreg_memory | false_alarm_rate | 2 | +0.072 | 0% |
| knn | gbm_checks | cause_macro_f1 | 2 | -0.053 | 0% |
| knn | gbm_checks | error_auroc | 2 | -0.004 | 50% |
| knn | gbm_checks | false_alarm_rate | 2 | +0.053 | 0% |
| knn | gbm_memory | cause_macro_f1 | 2 | -0.115 | 0% |
| knn | gbm_memory | error_auroc | 2 | -0.109 | 0% |
| knn | gbm_memory | false_alarm_rate | 2 | +0.053 | 0% |
| knn | laya | cause_macro_f1 | 1 | +0.226 | 100% |
| knn | laya | error_auroc | 1 | +0.057 | 100% |
| knn | laya | false_alarm_rate | 1 | +0.040 | 0% |
| logreg_checks | logreg_memory | cause_macro_f1 | 2 | -0.064 | 0% |
| logreg_checks | logreg_memory | error_auroc | 2 | -0.096 | 0% |
| logreg_checks | logreg_memory | false_alarm_rate | 2 | +0.000 | 0% |
| logreg_checks | gbm_checks | cause_macro_f1 | 2 | +0.039 | 100% |
| logreg_checks | gbm_checks | error_auroc | 2 | +0.003 | 100% |
| logreg_checks | gbm_checks | false_alarm_rate | 2 | -0.019 | 50% |
| logreg_checks | gbm_memory | cause_macro_f1 | 2 | -0.023 | 50% |
| logreg_checks | gbm_memory | error_auroc | 2 | -0.102 | 0% |
| logreg_checks | gbm_memory | false_alarm_rate | 2 | -0.019 | 50% |
| logreg_checks | laya | cause_macro_f1 | 1 | +0.290 | 100% |
| logreg_checks | laya | error_auroc | 1 | +0.062 | 100% |
| logreg_checks | laya | false_alarm_rate | 1 | -0.036 | 100% |
| logreg_memory | gbm_checks | cause_macro_f1 | 2 | +0.103 | 100% |
| logreg_memory | gbm_checks | error_auroc | 2 | +0.099 | 100% |
| logreg_memory | gbm_checks | false_alarm_rate | 2 | -0.019 | 50% |
| logreg_memory | gbm_memory | cause_macro_f1 | 2 | +0.041 | 100% |
| logreg_memory | gbm_memory | error_auroc | 2 | -0.006 | 0% |
| logreg_memory | gbm_memory | false_alarm_rate | 2 | -0.019 | 50% |
| logreg_memory | laya | cause_macro_f1 | 1 | +0.353 | 100% |
| logreg_memory | laya | error_auroc | 1 | +0.143 | 100% |
| logreg_memory | laya | false_alarm_rate | 1 | -0.036 | 100% |
| gbm_checks | gbm_memory | cause_macro_f1 | 2 | -0.062 | 0% |
| gbm_checks | gbm_memory | error_auroc | 2 | -0.105 | 0% |
| gbm_checks | gbm_memory | false_alarm_rate | 2 | +0.000 | 0% |
| gbm_checks | laya | cause_macro_f1 | 1 | +0.288 | 100% |
| gbm_checks | laya | error_auroc | 1 | +0.056 | 100% |
| gbm_checks | laya | false_alarm_rate | 1 | +0.001 | 0% |
| gbm_memory | laya | cause_macro_f1 | 1 | +0.352 | 100% |
| gbm_memory | laya | error_auroc | 1 | +0.147 | 100% |
| gbm_memory | laya | false_alarm_rate | 1 | +0.001 | 0% |

## Caveats

- Laya trains on fewer groups than the MLP and stacking: it holds out a fixed validation set, while they use inner cross-validation on all training groups.
- Laya's banking validation sets have fewer than 20 rows, so Laya keeps temperature 1 (uncalibrated); compare Brier score and ECE with that in mind.
- Each repeat combines the k separately trained fold models.
- Development-scale data: treat these as comparisons, not benchmark claims.
