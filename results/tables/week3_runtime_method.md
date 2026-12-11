# Week 3 Task 1: decoder timing method

**Status: Task 1's harness and alignment checks ran in [the saved Colab notebook](../../notebooks/decoder_runtime_motivation.ipynb), section 9. The timing check uses a stand-in rule, not a trained router. The preliminary trained-router numbers at the end of this note have no committed run code or raw timing records and are not verified Task 1 results.**

## What was built

- `src/router/benchmark.py`: shot format helpers, alignment checks, and a same-shot timing harness.
- `tests/test_benchmark.py`: 21 focused offline checks (hand-checked counts, call counts, order rotation, saving formula, routed-vs-direct check, and a real PyMatching 2.4.0 check on a small surface-code DEM).
- Notebook section 9: saved alignment outputs for the six experiments from section 8 and a plumbing check of the harness. The compact [alignment report](week3_alignment_report.csv) and [timing blocks](week3_timing_plumbing_runs.csv) are saved with this note; neither file contains shot-level rows.

## Alignment method

1. Turn each dataset row back into raw detector events: take the first `round_widths[t]` positions of each time step and join them (`unpad_syndrome`). Check that `sum(round_widths)` equals the DEM detector count.
2. Match rows to archive shots by their event vector (`match_shots`). Event patterns repeat, so a match is a set of candidate archive shots. Report matched, unmatched, unique and ambiguous rows.
3. For matched rows, count conflicts between the dataset's `label`, `pymatching`, `correlated_matching` and the archive's actual/stored values for the candidate shots.
4. Recompute PM and CM (PyMatching 2.4.0, same DEM) on the dataset rows' own events and count differences from the stored predictions (`compare_predictions`).

Verdict rule (`alignment_verdict`): `aligned` = every row matched and zero conflicts; `events_only` = every row matched but some conflicts; `partial`; `not_aligned`. Stored-prediction LER and recomputed-prediction LER are always reported separately.

The earlier benchmark found reconstructed CM differs from the stored CM on 381-2,579 of 10,000 shots per configuration, and reconstructed PM differs on 304-338 shots for the two distance-5, 25-round settings. If step 4 shows the same on dataset rows, stored-decoder results and measured runtime cannot be combined.

## Timing method

- Mode: sequential per-shot (the router decides before decoding each shot). Batch results, if any, are reported separately.
- Three paths on the same ordered shots and the same CPU: always PM, always CM, routed. Routed = feature extraction + model inference + threshold decision + selected decoder.
- Outside every timer: data loading, decoder graph construction (timed separately and recorded), feature setup, model loading.
- Warm-up: every path runs the same first shots before timing.
- Order: repetition r uses permutation r mod 6 of the three paths. Garbage collection is paused inside each block. Default 6 repetitions, optional extra passes per block for short workloads.
- Reported: median, quartiles and spread per path, `100 x (T_CM - T_routed) / T_CM` (negative = router slower than always-CM) with the per-repetition range, CM usage on the timed shots, plus package versions, CPU model, timer details, experiment and shot count.
- Check before trusting a timing: routed predictions must equal direct decoding on the selected shots (`check_routed_predictions`, mismatches must be 0).
- Fallback estimate if alignment fails: `(1 - CM usage) x (T_CM - T_PM)` (`break_even_estimate_us`). This is gross avoided decoder time, not a measured saving.

## Things to watch

- The featurizer pads raw events back to the dataset layout and then calls the Week 2 extractor, so that step is counted as router overhead. A faster direct-from-events extractor could change the result; if one is used it must be tested against `row_features`.
- Per-shot Python overhead (feature extraction, `predict_proba` on one row) may be larger than the CM-minus-PM gap in the saved AMD EPYC run (about 2.4-2.6 us at distance 3, 12.3-12.7 us at distance 5 with 5 rounds, 89.9-93.3 us at distance 5 with 25 rounds, sequential mode). Whether the trained router saves time can only be settled by measuring it on the same shots and CPU.
- The plumbing check in notebook section 9 uses a stand-in rule (event density), not the trained router. Its timings are not a result.
- Timing intervals were wide in some earlier configurations; repeat on a stable CPU before a final claim.

## Alignment results (Colab run, section 9)

| Experiment | Dataset rows | Matched | Ambiguous | Label / PM / CM conflicts | Recomputed PM / CM mismatches | Verdict |
| --- | ---: | ---: | ---: | --- | --- | --- |
| surface_code_bX_d3_r05_center_3_5 | 5,000 | 5,000 | 1,837 | 575 / 0 / 0 | 0 / 207 | events_only |
| surface_code_bZ_d3_r05_center_3_5 | 5,000 | 5,000 | 1,918 | 297 / 0 / 0 | 0 / 173 | events_only |
| surface_code_bX_d5_r05_center_5_5 | 5,000 | 5,000 | 1 | 0 / 0 / 0 | 0 / 262 | aligned |
| surface_code_bZ_d5_r05_center_5_5 | 5,000 | 5,000 | 4 | 0 / 0 / 0 | 0 / 242 | aligned |
| surface_code_bX_d5_r25_center_5_5 | 5,000 | 5,000 | 0 | 0 / 0 / 0 | 167 / 1320 | aligned |
| surface_code_bZ_d5_r25_center_5_5 | 5,000 | 5,000 | 0 | 0 / 0 / 0 | 151 / 1176 | aligned |

Saved section 9 run settings: dataset revision `9c51b27ffc51ed7ff3ef3a72167ebf4862d1f2f3`, split `validation`, `stim` 1.16.0, `pymatching` 2.4.0, scikit-learn 1.6.1, Python 3.13.18, NumPy 2.4.6, AMD EPYC 7B12 (two logical CPUs, Colab, Linux x86_64). The saved output was produced while `ROUTER_REF` named the moving `week3-task1` branch; it did not print the resolved commit. The notebook now pins the benchmark implementation commit `4538c2e0e6fdd9dcd3670ffcfdc7b32e3ea4ed32` for future reruns. The saved outputs predate that pin.

## Alignment findings

- **Events and detector counts:** all 5,000 dataset rows per experiment matched an archive shot (of 50,000), and `sum(round_widths)` equals the DEM detector count in all six.
- **Distance 5 (all four):** `aligned`. Stored label, PM and CM never conflict with the matched archive shots.
- **Distance 3, 5 rounds:** `events_only`. Many identical syndromes occur in the archive with different labels (575 and 297 label-conflict rows), so a row cannot be tied to one archive shot by events alone. PM and CM conflicts are still 0.
- **Recomputed PM:** identical to stored PM at 5 rounds; differs on 167 (X) and 151 (Z) of 5,000 shots (about 3%) at distance 5, 25 rounds.
- **Recomputed CM:** differs from stored CM on 3.5-5.2% of shots at 5 rounds and 23.5-26.4% at distance 5, 25 rounds.
- **Verdict:** rows align on events, but the PyMatching 2.4.0 CM is not the decoder behind the stored CM predictions. Report stored-prediction results (rescue labels, router LER, CM usage) and recomputed-decoder results (runtime) as separate, labeled experiments. A net-savings claim may come only from the recomputed-decoder experiment, with the router's actual choices on the same shots; it must not be presented as the stored-decoder test result.

## Saved Task 1 timing check

The stand-in event-density rule routed 542 of 1,000 shots to CM, and its routed predictions matched direct decoding on every shot. Six repeated blocks on the saved AMD EPYC run gave medians of 6.36 µs/shot for always-PM, 9.07 µs/shot for always-CM, and 122.36 µs/shot for the stand-in routed path. These values match the [timing-block CSV](week3_timing_plumbing_runs.csv). They verify the harness plumbing only; they do not measure a trained router's performance.

## Preliminary trained-router timings (not verified by this branch)

The table below was reported for a separate Intel Xeon Colab run. This branch does not contain its trained model identity, threshold, run code, raw timing blocks, or per-configuration routed-versus-direct checks. Keep these figures separate from the saved AMD Task 1 run and do not use them as a final time-saving result until the supporting run is provided.

| Config (basis, d, rounds) | CM usage | T_PM us | T_CM us | T_router us | Saving vs CM | Router overhead us | Best-case avoided us (zero overhead) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bX d3 r5 | 2.3% | 10.43 | 19.65 | 506.55 | -2477.5% | 496 | 9.0 |
| bZ d3 r5 | 1.7% | 11.23 | 15.11 | 385.62 | -2452.1% | 374 | 3.8 |
| bX d5 r5 | 1.1% | 23.00 | 46.60 | 384.89 | -725.9% | 362 | 23.3 |
| bZ d5 r5 | 0.5% | 28.61 | 58.65 | 473.42 | -707.2% | 445 | 29.9 |
| bX d5 r25 | 8.6% | 112.96 | 285.80 | 623.46 | -118.1% | 496 | 158.0 |
| bZ d5 r25 | 8.5% | 115.15 | 287.65 | 642.43 | -123.3% | 513 | 157.8 |

`router overhead = T_router - (usage x T_CM + (1 - usage) x T_PM)`; `best-case avoided = (1 - usage) x (T_CM - T_PM)`. The accompanying report says the first configuration used 1,000 shots and six repetitions with zero routed-versus-direct mismatches. The shot counts, repetition counts, quartiles, and routed-versus-direct checks for the other five configurations are not recorded here.

**Preliminary interpretation:** the reported router time is higher than always-CM in all six configurations (-118% to -2,478% saving). The implied overhead is about 360-510 µs per shot. Its source and component costs need to be established by a reproducible trained-router run before drawing a performance conclusion.

For the reported Intel Xeon timings, the gross avoided decoder time would be 3.8-9.0 µs per shot at distance 3, 23-30 µs at distance 5 with 5 rounds, and about 158 µs at distance 5 with 25 rounds. These are estimates for that separate run, not the saved AMD run.

The separate report describes these as PyMatching 2.4.0 recomputed-decoder timings, not timings of the decoders that produced the stored predictions. Task 4 must verify that description with its own saved run.
