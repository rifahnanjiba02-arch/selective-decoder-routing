# Week 3 Task 1: decoder timing method

**Status: harness built and tested offline. The alignment verdict is recorded below (Colab run of section 9). Real router timing results are NOT recorded yet; the plumbing run is not a result.** Alignment source: [the runtime notebook](../../notebooks/decoder_runtime_motivation.ipynb).

## What was built

- `src/router/benchmark.py`: shot format helpers, alignment checks, and a same-shot timing harness.
- `tests/test_benchmark.py`: 21 focused offline checks (hand-checked counts, call counts, order rotation, saving formula, routed-vs-direct check, and a real PyMatching 2.4.0 check on a small surface-code DEM).
- Notebook section 9: runs the alignment on the six experiments from section 8 and a plumbing check of the harness.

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
- Per-shot Python overhead (feature extraction, `predict_proba` on one row) may be of the same size as the CM-minus-PM gap measured earlier (about 4-10 us at distance 3, 22-33 us at distance 5 with 5 rounds, 155-202 us at distance 5 with 25 rounds). Whether the router saves time can only be settled by measuring it.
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

Run settings: dataset revision `9c51b27ffc51ed7ff3ef3a72167ebf4862d1f2f3`, split `validation`, repository commit `<fill: git rev-parse --short HEAD on week3-task1>`, `stim` 1.16.0, `pymatching` 2.4.0, Python 3.13.18, numpy 2.4.6, CPU model Intel(R) Xeon(R) CPU @ 2.20GHz (2 logical CPUs, Colab, Linux x86_64).

## Alignment findings

- **Events and detector counts:** all 5,000 dataset rows per experiment matched an archive shot (of 50,000), and `sum(round_widths)` equals the DEM detector count in all six.
- **Distance 5 (all four):** `aligned`. Stored label, PM and CM never conflict with the matched archive shots.
- **Distance 3, 5 rounds:** `events_only`. Many identical syndromes occur in the archive with different labels (575 and 297 label-conflict rows), so a row cannot be tied to one archive shot by events alone. PM and CM conflicts are still 0.
- **Recomputed PM:** identical to stored PM at 5 rounds; differs on 167 (X) and 151 (Z) of 5,000 shots (about 3%) at distance 5, 25 rounds.
- **Recomputed CM:** differs from stored CM on 3.5-5.2% of shots at 5 rounds and 23.5-26.4% at distance 5, 25 rounds.
- **Verdict:** rows align on events, but the PyMatching 2.4.0 CM is not the decoder behind the stored CM predictions. Report stored-prediction results (rescue labels, router LER, CM usage) and recomputed-decoder results (runtime) as separate, labeled experiments. A net-savings claim may come only from the recomputed-decoder experiment, with the router's actual choices on the same shots; it must not be presented as the stored-decoder test result.



## Timing results (trained router, sequential per-shot, Colab Xeon 2.20 GHz)

| Config (basis, d, rounds) | CM usage | T_PM us | T_CM us | T_router us | Saving vs CM | Router overhead us | Best-case avoided us (zero overhead) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bX d3 r5 | 2.3% | 10.43 | 19.65 | 506.55 | -2477.5% | 496 | 9.0 |
| bZ d3 r5 | 1.7% | 11.23 | 15.11 | 385.62 | -2452.1% | 374 | 3.8 |
| bX d5 r5 | 1.1% | 23.00 | 46.60 | 384.89 | -725.9% | 362 | 23.3 |
| bZ d5 r5 | 0.5% | 28.61 | 58.65 | 473.42 | -707.2% | 445 | 29.9 |
| bX d5 r25 | 8.6% | 112.96 | 285.80 | 623.46 | -118.1% | 496 | 158.0 |
| bZ d5 r25 | 8.5% | 115.15 | 287.65 | 642.43 | -123.3% | 513 | 157.8 |

`router overhead = T_router - (usage x T_CM + (1 - usage) x T_PM)`; `best-case avoided = (1 - usage) x (T_CM - T_PM)`. For the first config the run used 1,000 shots and 6 repetitions, and routed predictions equalled direct decoding on all shots (0 mismatches). Confirm shots, repetitions and the routed-vs-direct check for the other five configs before submitting; their quartiles are not recorded here.

**Result: no measured saving in any of the six configurations.** The router was slower than always-CM everywhere (-118% to -2,478%). Router overhead is about 360-510 us per shot in every config, regardless of distance or rounds, so it is a roughly fixed cost, most likely per-shot Python work (padding events back to the dataset layout, building a one-row table, a one-row `predict_proba`). The overhead was not broken down into feature, model and decoder time.

The most routing could avoid is 3.8-9.0 us per shot at distance 3, 23-30 us at distance 5 with 5 rounds, and about 158 us at distance 5 with 25 rounds. The overhead exceeds all of these. Only distance 5, 25 rounds is close enough to matter: a router with under about 50 us total overhead could in principle save time there, which would need roughly a tenfold cut in overhead and has not been tested.

These timings use PyMatching 2.4.0 recomputed decoders (see alignment verdict above), not the decoders that produced the stored predictions.
