# Project completion plan: accurate routing with measured time saving

## Two-day finish

This is a **two-day evaluation and report**, centered on a PM–router–CM runtime graph and its accuracy tradeoff. It can establish where the router sits between the two decoders on the configurations and workload sizes actually measured. It cannot establish performance on unseen experiments, CPUs, or quantum hardware.

The 16 small Week 3 result files are now in `results/`. The Task 3 model ZIP and original Task 4 ZIP remain the handoff records outside Git.

| Time | Owner and action | End-of-block decision |
| --- | --- | --- |
| **Day 1, first half** | Owner 1 freezes a new test sample with zero overlap with Week 3's 100,000 shots and declares two configurations with contrasting CM usage, the shot counts, the online timing method, and the accuracy margin. Owner 2 checks that the same shots can be decoded and timed in both configurations. | If alignment fails for a configuration, drop it from the combined accuracy-and-time claim and record why. |
| **Day 1, second half** | Owner 2 makes the focused PM–router–CM runtime graph with warm per-shot time and setup-inclusive workload time. If time remains, benchmark a direct cheap model path. Owner 3 may try one simple cost-aware classical model using train and validation only, then freezes **one** primary router and threshold if it improves the tradeoff. | The graph and the frozen VQC result are sufficient to continue. Do not start an open-ended model search. |
| **Day 2, first half** | Owner 4 evaluates the frozen primary router and PM/CM baselines on the new disjoint test shots. Recompute predictions on the same ordered shots used for runtime wherever possible. Run repeated cold and warm online timings for the declared workloads. | Measure the router's LER gap to both baselines and total-time difference from CM separately, by configuration. |
| **Day 2, second half** | All owners audit tables, update the PM–router–CM runtime and LER-versus-time figures, update README and the report, and archive the runnable model/protocol/results. | Publish the measured tradeoff, including where warm routing saves time and where setup prevents a total saving. |

The minimum finished project is a reproducible result with PM and CM baselines, the selected router, paired LER uncertainty, warm runtime, setup-inclusive workload time, and the limits of the claim. The [focused runtime graph](../results/figures/week3_pm_router_cm_runtime.png) already provides the first timing view for one configuration. If a new model or fresh same-shot test cannot finish by the Day 1/Day 2 gate, use the already completed Week 3 held-out accuracy and the separate measured timing study as the final result; state that no general total-time saving has been established. Do not merge those two workloads into a single result.

## Where we stand (15 December 2026)

Week 3 has answered the first question, but has not established the full project goal. The frozen VQC router chose correlated matching (CM) on 50.049% of the 100,000 held-out shots. Its stored-prediction logical error rate (LER) was 27.308%, versus 28.459% for always-PyMatching (PM) and 26.531% for always-CM. It improves on PM by 1.151 percentage points, but trails CM by 0.777 points. The latter paired 95% interval is 0.656–0.899 points, so this is a real accuracy gap in the evaluated sample.

The original per-shot VQC path took 18,986.5 microseconds per shot on one 500-shot configuration, versus 45.7 for CM. The exact frozen-VQC lookup in notebook 05 section 12 matched the VQC's decisions on those 500 shots and reduced warm routing time to 40.7 microseconds, versus 45.2 for CM. Its 1.054-second build cost needs about 234,263 subsequent shots **of that same configuration** to break even. The evaluated 500-shot workload therefore has no total time saving. The stored-prediction test and the recomputed-decoder timing test are different experiments; their LER and runtime cannot be combined into one measured point.

These values are recorded in `results/model_scores/week3_final.md` and its companion tables. The frozen model and preprocessing in `week3_task3_handoff.zip` are available and the Task 4 note records the matching handoff hash. Preserve both original ZIPs and their checksums with the analysis handoff; do not put model binaries or raw shots in Git.

## The main question

Can a router choose PM for cheaper shots and CM for shots that benefit from it, and where does it fall between always-PM and always-CM on **accuracy and complete time per workload**? A router between the two baselines is a valid tradeoff result. We must report accuracy and runtime on the same shots and decoder implementation when making a combined claim. A lower CM-call fraction alone is insufficient.

Use two explicit workload modes:

- **Sequential online routing (primary):** each shot is routed before its selected decoder runs. Include feature extraction, decision, selected decoder, and model/table setup in total workload time. Report warm per-shot time separately.
- **Batch routing (optional after the primary result):** include grouping, array conversion, and batch decoding costs. PyMatching's `decode_batch` may change the baseline and the benefit of routing. Do not substitute batch numbers for online numbers.

Before optimization, record the intended shot count per fixed configuration. Until a real deployment count is known, use 500, 5,000, and 50,000 shots as declared scenarios and show a clearly labeled extrapolated break-even count. For each configuration calculate `T_total(N) = T_setup + N × T_warm_per_shot` from measured components, and confirm any claimed saving with an actual end-to-end run at an available workload size. A lookup built for one configuration must be rebuilt or loaded for another.

Record decoder-graph construction separately and use the same inclusion rule for the router and fixed-decoder baselines when calculating total workload time.

## Four work packages

| Owner | Work | Deliverable and gate |
| --- | --- | --- |
| **1. Evidence and protocol** | Save the small Task 4 result files, verify the ZIP and model-handoff identifiers, choose the new disjoint evaluation rows before tuning, define representative configurations and shot-count scenarios. Record whether each configuration's archive shots align with the published rows and decoder predictions. | A frozen follow-up protocol, row/config identifiers, environment record, and an explicit table of which stored and recomputed outcomes can be compared. Select any new rows from the unused part of the published test split with recorded sampling code, and verify zero overlap with Week 3's 100,000 rows. No new model selection on either test sample. |
| **2. Fast execution** | Extend the exact VQC lookup to the two declared configurations. Record reachable state count, memory, build/load time, exact decision agreement, and cold/warm routing time. If a table exceeds the implementation cap or has an impractical break-even count, use a direct cheap model instead. Measure online mode first; batch mode is optional after the primary result. | Reproducible same-shot timings against always-PM and always-CM, with setup included for each declared workload. Stop the lookup path where it cannot pay back. |
| **3. Accuracy and cost-aware router** | Train on train rows and select on validation rows only. Compare the frozen VQC, a fast classical router, and a simple configuration-only policy. Estimate **net benefit of CM** as `P(PM wrong, CM correct | features) − P(PM correct, CM wrong | features)`; the first term counts rescues and the second counts harmful switches. Choose a threshold using measured routing cost and an accuracy constraint, rather than CM usage alone. Keep decoder predictions and labels out of input features. | Frozen model, preprocessing, threshold, validation LER-versus-total-time frontier, and a loadable handoff. The candidate must beat PM in LER and meet the declared timing target on validation/benchmark work before final evaluation. |
| **4. Independent final evaluation and report** | After the first three handoffs are frozen, run the one selected primary router and predeclared baselines once on the new disjoint holdout. Recompute PM, CM, and routed predictions on the same ordered shots used for timing where alignment permits. Measure full online workload time, paired LER differences, uncertainty, subgroups, and cost versus accuracy. | A final notebook, tables, figures, reproducibility notes, and a report showing the measured tradeoff and exactly where total time saving holds. The previous Week 3 100,000-shot result remains the original result; this is a labeled follow-up informed by that earlier result. |

Work packages 1–3 can start together, with package 1 freezing the test protocol before package 3 opens new evaluation rows. Package 4 depends on the frozen artifacts from all three.

## Decision rules before the new holdout

1. Define the primary workload before the new holdout. Report the router's LER difference from **both** PM and CM with paired uncertainty. No fixed gap to CM is required to present an accuracy–runtime tradeoff. Set and freeze an accuracy margin only if making a separate claim that the router is nearly as accurate as CM.
2. Claim time saving only when measured **total** router time, including setup at the declared shot count, is below always-CM on the same shots, CPU, decoder versions, and execution mode. Also show the warm per-shot time and break-even count. Repeat timing blocks and report spread.
3. Present PM, the router, and CM on the same runtime graph and show their LERs alongside it. A router between PM and CM can establish the tradeoff; claim **total time saving** only at workload sizes that satisfy rule 2. Configuration and round subgroups matter: on the original test, the VQC used CM on about 92.3% of 25-round shots, leaving little room for time saving there.
4. Complete the project as a measured tradeoff study: show the accuracy gain over PM, the gap to CM, routing overhead, and the settings where any speedup is real. Do not describe a usage reduction or warm-only speedup as overall time saved.

## Remaining sequence

1. Freeze the new protocol and disjoint holdout before fitting or tuning any follow-up candidate. The already opened Week 3 100,000 shots can guide the research question, but cannot act as a fresh final test.
2. Run the lookup feasibility and one cheap-model validation study. Choose one operating point and one primary timing mode before opening the new holdout.
3. Perform the independent same-shot evaluation if the Day 1 gate passes, then write the final project report with all positive and negative findings.
