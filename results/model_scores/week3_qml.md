# Week 3 QML (VQC) validation note

**Status:** run completed in Colab; development result on validation rows only. The test split was not requested. Source commit for shared code: `d6ac6681380c227f0153ab59c5ee32d92526015e`.

## Predeclared settings
- Features / qubits (7): detection_event_count, event_density, active_rounds, maximum_round_activity, distance, rounds, basis (no data-driven selection; `basis` coded X=0, Z=1).
- Preprocessing fitted on train only: StandardScaler, clip to [-3, 3], rescale to [-pi, pi].
- Circuit: AngleEmbedding (RY) + 2 StronglyEntanglingLayers, readout <Z0>, score = sigmoid(scale*<Z0> + bias).
- Loss/optimizer: class-weighted BCE; Adam, learning rate 0.05, batch 128; seed 42.
- Budget: <= 400 steps and <= 30 min; circuit trained on a seeded 10,000-row subset of the 50,000 train rows.
- Data: dataset revision `9c51b27ffc51ed7ff3ef3a72167ebf4862d1f2f3`; 50,000 train and 10,000 validation rows, sampling seed 42 (same rows as Week 2); validation rescue prevalence 0.0967 (967/10,000).

## Run result
- Stop reason: **step_cap_reached** after 400 steps.
- Training wall-clock: 48.5 s. Scoring 10,000 validation rows: 1.69 s (batched statevector simulation on the Colab CPU, not a per-shot router time).
- Reload check: saved parameters + scaler reproduce all 10,000 validation scores.

## Rescue-target metrics (same 10,000 validation rows; threshold 0.5 for P/R/F1)
|                        |   average_precision |   precision |   recall |       f1 |
|:-----------------------|--------------------:|------------:|---------:|---------:|
| vqc                    |            0.173108 |    0.14786  | 0.746639 | 0.246838 |
| logistic_regression_33 |            0.187496 |    0.163719 | 0.746639 | 0.268551 |
| logistic_regression_7  |            0.184154 |    0.163148 | 0.735264 | 0.267042 |
| dummy                  |            0.0967   |    0        | 0        | 0        |

## System results at diagnostic operating points
`@budget<=50%` uses the validation threshold with the largest CM usage not above 50% for that model. This is not the Task 3 selection.

|                                                |   logical_error_rate |   correlated_usage |   rescues_captured |   harmful_switches |
|:-----------------------------------------------|---------------------:|-------------------:|-------------------:|-------------------:|
| always_pymatching                              |               0.2816 |             0      |                  0 |                  0 |
| always_correlated_matching                     |               0.2622 |             1      |                967 |                773 |
| vqc @0.5                                       |               0.2693 |             0.4883 |                722 |                599 |
| vqc @budget<=50% (t=0.4905)                    |               0.2682 |             0.5    |                742 |                608 |
| logistic_regression_33 @0.5                    |               0.2693 |             0.441  |                722 |                599 |
| logistic_regression_33 @budget<=50% (t=0.4616) |               0.2688 |             0.5    |                772 |                644 |
| logistic_regression_7 @0.5                     |               0.2697 |             0.4358 |                711 |                592 |
| logistic_regression_7 @budget<=50% (t=0.4575)  |               0.2686 |             0.4999 |                773 |                643 |
| two_decoder_oracle                             |               0.1849 |             0.0967 |                967 |                  0 |

## Reading the result
VQC average precision is 0.1731 against 0.1875 for Logistic Regression on all 33 features and 0.1842 for Logistic Regression on the same 7 features (rescue prevalence 0.0967, the Dummy AP). Scores are not checked for calibration. Task 3 decides whether the VQC enters the model comparison and freeze using the shared 50% CM-usage rule.

## Limits
Simulated circuit (no quantum hardware); one seed; a 7-feature, 10,000-row-subset model compared with classical models that use all 33 features and 50,000 rows; within-experiment published splits, so no unseen-experiment claim. Package versions: python 3.13.18, pennylane 0.45.1, scikit-learn 1.6.1, numpy 2.4.6, pandas 2.2.3, datasets 5.0.1.
