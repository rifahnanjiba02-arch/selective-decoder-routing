# Week 3 Task 1: decoder timing method

**Status: harness built and tested offline. The alignment verdict is NOT recorded yet.** It needs the Colab run of section 9 in [the runtime notebook](../../notebooks/decoder_runtime_motivation.ipynb) (Zenodo archive and Hugging Face are not reachable from the offline test environment). Fill in the table at the bottom after that run.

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

## Alignment results (fill in after the Colab run)

| Experiment | Dataset rows | Matched | Ambiguous | Label / PM / CM conflicts | Recomputed PM / CM mismatches | Verdict |
| --- | ---: | ---: | ---: | --- | --- | --- |
| surface_code_bX_d3_r05_center_3_5 | | | | | | |
| surface_code_bZ_d3_r05_center_3_5 | | | | | | |
| surface_code_bX_d5_r05_center_5_5 | | | | | | |
| surface_code_bZ_d5_r05_center_5_5 | | | | | | |
| surface_code_bX_d5_r25_center_5_5 | | | | | | |
| surface_code_bZ_d5_r25_center_5_5 | | | | | | |

Run settings to record with it: dataset revision `9c51b27ffc51ed7ff3ef3a72167ebf4862d1f2f3`, split `validation`, repository commit, `stim` 1.16.0, `pymatching` 2.4.0, CPU model.
