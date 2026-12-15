# Week 3 final evaluation

**Status:** one predeclared held-out test comparison and one separate same-shot timing experiment. Frozen VQC handoff SHA-256: `87892e7fd631436bfd4848eb7aa3df93b441407a562a3a6ab5ca042595069c4b`. Task 3 source commit: `2f796b0e7f5ebf8c0311d793e31d90875c7d5151`. Task 4 code commit: `b09e57081f7b40df1007c2ce4c8ce015100b3d8e`. Dataset revision: `9c51b27ffc51ed7ff3ef3a72167ebf4862d1f2f3`. The published test split was sampled once: 100,000 rows, seed 42, fingerprint `2aa22d1dca52b9cb`.

## Frozen choice and validation replay

VQC, threshold `0.49101712094315775`, route to correlated matching when score is `>=` threshold. The reloaded model reproduced the 10,000-row validation summary before test access: LER 0.2681, CM usage 0.4997, 742 rescues and 607 harmful switches. No fit or threshold choice used test data. The descriptive test curve used thresholds saved in `results/tables/week3_pretest_protocol.json` from validation scores.

## Held-out stored-prediction system result

All methods use the same ordered 100,000 test rows. LER means fraction of final logical predictions wrong; CM usage is a selection fraction, not a measured time saving.

| method                     |   shots |   errors |   logical_error_rate |   correlated_usage |   rescues_captured |   harmful_switches |
|:---------------------------|--------:|---------:|---------------------:|-------------------:|-------------------:|-------------------:|
| always_pymatching          |  100000 |    28459 |             0.284590 |           0.000000 |                  0 |                  0 |
| always_correlated_matching |  100000 |    26531 |             0.265310 |           1.000000 |               9562 |               7634 |
| frozen_router              |  100000 |    27308 |             0.273080 |           0.500490 |               7248 |               6097 |
| two_decoder_oracle         |  100000 |    18897 |             0.188970 |           0.095620 |               9562 |                  0 |

Against always-PyMatching, the frozen router changes LER by -0.011510; against always-CM, by +0.007770. It calls CM 500.5 times per 1,000 shots, captures 7248 rescues and makes 6097 harmful switches.

### Paired LER differences (router minus baseline; 95% paired normal intervals)

| comparison                              |   shots |   difference_a_minus_b |   confidence |    ci_low |   ci_high |   a_wrong_b_correct |   a_correct_b_wrong | method                                               |
|:----------------------------------------|--------:|-----------------------:|-------------:|----------:|----------:|--------------------:|--------------------:|:-----------------------------------------------------|
| router minus always-PyMatching          |  100000 |              -0.011510 |     0.950000 | -0.013773 | -0.009247 |                6097 |                7248 | paired normal interval on per-shot error differences |
| router minus always-correlated-matching |  100000 |               0.007770 |     0.950000 |  0.006555 |  0.008985 |                2314 |                1537 | paired normal interval on per-shot error differences |

### Descriptive groups

`results/tables/week3_test_subgroups.csv` gives all four methods by basis, distance and rounds with group sizes. These are descriptive within-experiment checks, not separate model selection.

## Separate recomputed-decoder timing experiment

Configuration `surface_code_bX_d5_r05_center_5_5`; first 500 matching rows in the seeded test sample, in their original order; Google archive MD5 `a7fd8b481c3087090093106382dc217d`, DEM SHA-256 `84431cf9eb48d5be548cb7ddc10a921808ab8f7f5e5c6d0ff54532c3d388167c`. PyMatching 2.4.0 and Stim 1.16.0 on Intel(R) Xeon(R) CPU @ 2.20GHz; sequential per-shot mode, six rotated timing repetitions, equal warmup, decoder graph build outside timing. Routed-vs-direct mismatches: 0. Graph build times (seconds): {'pm': 0.004868336, 'cm': 0.006702527}.

Stored versus recomputed prediction mismatch counts on these shots: PM 0, CM 28. The recomputed LERs below belong to this timing workload and are separate from the stored-prediction test table.

| method                     |   shots |   errors |   logical_error_rate |   correlated_usage |   rescues_captured |   harmful_switches |
|:---------------------------|--------:|---------:|---------------------:|-------------------:|-------------------:|-------------------:|
| always_pymatching          |     500 |       81 |             0.162000 |           0.000000 |                  0 |                  0 |
| always_correlated_matching |     500 |       60 |             0.120000 |           1.000000 |                 38 |                 17 |
| frozen_router              |     500 |       74 |             0.148000 |           0.178000 |                 12 |                  5 |
| two_decoder_oracle         |     500 |       43 |             0.086000 |           0.076000 |                 38 |                  0 |

At the frozen threshold, median sequential time per shot was PM 23.148 microseconds, CM 45.746 microseconds and full routed path 18986.501 microseconds. Routed CM usage was 0.1780, and recomputed-decoder routed LER was 0.1480. The frozen router was 41404.34% slower than always-CM on this recomputed-decoder workload; no observed time saving is claimed. The per-repetition saving range was [-42745.72010785772, -23209.399730813373]. The gross avoided-decoder-time estimate before router overhead is 18.576 microseconds per shot; it is an estimate, distinct from the measured routed time.

`results/tables/week3_timing_blocks.csv` contains the repeated timing blocks and `results/tables/week3_timing_environment.json` records CPU, versions, timer, DEM, archive and handoff identifiers. `results/figures/week3_ler_vs_runtime.png` plots recomputed LER against measured end-to-end time for the fixed validation thresholds. `results/figures/week3_test_ler_vs_cm_usage.png` plots the stored-prediction test tradeoff.

## Limits

The model was selected on 10,000 validation rows from the published experiments; the held-out claim is for new shots within those experiments, not unseen experiments. The VQC is a simulated circuit, not quantum hardware. The timing experiment has one configuration and CPU; its PyMatching 2.4.0 predictions differ from the stored decoder predictions, so its LER and time cannot be combined with the stored-prediction test LER into one curve. Decoder usage alone is not a runtime saving.

## Exact frozen VQC lookup: post-evaluation speed implementation

For the fixed timing experiment, the lookup enumerated 4051 reachable feature summaries without test labels and scored them once with the frozen VQC. One-time build time was 1.054 seconds and the table used 21175 bytes. Its decisions and final decoded predictions matched the original VQC on all 500 timed shots.

Fresh same-shot median full-path times were PM 23.433, CM 45.171 and exact lookup routing 40.670 microseconds per shot. The original per-shot VQC path was 18986.501 microseconds per shot. Lookup routing saved 9.96% versus CM on this timed workload (negative means slower). The one-time build requires 234263 subsequent shots to amortize versus always CM at these measured per-shot times. These are post-evaluation implementation measurements, not a new held-out model selection.

`results/tables/week3_fast_lookup_runtime.csv` and `results/tables/week3_fast_lookup_timing_blocks.csv` contain the optimized measurements. `results/tables/week3_fast_lookup_details.json` records the table build and amortization calculation. `results/figures/week3_fast_lookup_runtime.png` compares complete paths.

### Focused PM–router–CM runtime graph

The [runtime figure](../figures/week3_pm_router_cm_runtime.png) places the three measured paths side by side for the same 500 shots. With the lookup already built, PM took 23.43, the router 40.67, and CM 45.17 microseconds per shot. The router therefore sits between PM and CM and is 9.96% faster than always-CM in warm sequential routing. On these same recomputed-decoder shots, the respective LERs were 16.2%, 14.8%, and 12.0%.

The figure's second panel **calculates** 500-shot totals from the measured warm medians plus the measured 1.054-second one-time lookup build: PM 11.7 ms, router 1.075 s, and CM 22.6 ms. Decoder graph construction is excluded for all paths. This calculation is not a newly timed cold run. At 500 shots, setup dominates and the router is slower overall; the modeled router/CM break-even is about 234,263 subsequent shots of this same configuration. The figure is generated from the saved CSV and JSON by `scripts/plot_week3_runtime.py`.
