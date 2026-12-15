# Project completion plan: report the measured routing tradeoff

## Decision and scope

Finish the project from the completed Week 3 runs. The Zenodo archive is currently unavailable from Colab and no copy of its detector error model is available to the team. The cached-lookup section appended to notebook 05 has **not** produced a result. No new dataset, model, holdout, or Colab run is required for this report.

The research question is: **On Google-derived surface-code shots, how much logical-error improvement over always-PyMatching can selective routing obtain while using correlated matching less often, and what happens to runtime after routing overhead and setup?** A result between the two fixed decoders is a valid accuracy–cost tradeoff. The report must distinguish decoder usage, measured warm runtime, and setup-inclusive total time.

Our primary evidence is the [Week 3 final note](../results/model_scores/week3_final.md). On the predeclared 100,000-shot stored-prediction test, PyMatching (PM), the frozen VQC router, and correlated matching (CM) had logical error rates (LERs) of 28.459%, 27.308%, and 26.531%. The router called CM on 50.049% of shots. Separately, on one 500-shot recomputed-decoder configuration, the exact frozen-VQC lookup took 40.670 microseconds per shot after construction, between PM's 23.433 and CM's 45.171. Building that lookup took 1.054 seconds, so the **calculated** 500-shot router total is about 1.075 seconds versus 22.6 milliseconds for CM. A total saving on that 500-shot workload was not observed. The reported 234,263-shot break-even is an extrapolation for that same configuration, not a measured long run.

The [report-writing guide](../paper/REPORT_WRITING_GUIDE.md) gives every section's argument, source, figure, and table.

## Two-day finish with four owners

| Owner | Day 1 | Day 2 handoff |
| --- | --- | --- |
| **1. Literature and question** | Draft the introduction and a focused review of [Chongder's 2026 confidence-gated neural-decoding preprint](https://arxiv.org/abs/2607.05814). Explain precisely how its simulated neural-fast-path/MWPM escalation differs from our real-data PM/CM selector. | Check citations, scope statements, and that the paper's numbers are never presented as directly comparable to ours. |
| **2. Data and method** | Write the dataset, split, leakage boundary, router target, model selection, freeze, and evaluation protocol from the pinned repo records. | Check all methods against notebooks 00–05 and list reproducibility identifiers and limitations. |
| **3. Accuracy results** | Assemble the validation and held-out tables; write the main LER-versus-CM-usage result and paired uncertainty. | Check that the 100,000-shot stored-prediction result stays separate from the 500-shot recomputed-decoder result. |
| **4. Runtime and integration** | Place the PM–router–CM runtime figure and write warm, setup, and break-even interpretations. | Integrate the report, write discussion/conclusion/abstract, check all captions and paths, and export the final document. |

Owners can draft in parallel. By the end of Day 1, assemble one report draft with every section and figure/table placeholder filled. Use Day 2 for consistency checks, references, figure quality, and final export. A new experiment is outside this two-day scope.

## Claims that the report can make

1. On the specified 100,000 within-experiment test shots using **stored predictions**, the frozen router improves LER over always-PM by 1.151 percentage points while using CM on about half the shots; always-CM remains 0.777 points better in LER. Quote the paired intervals from the saved table.
2. On one **separate** 500-shot configuration with recomputed PyMatching 2.4.0 decoders, the exact lookup preserves all frozen VQC decisions and routed predictions and places warm runtime between PM and CM. The 500-shot recomputed LERs are 16.2%, 14.8%, and 12.0% for PM, router, and CM.
3. The lookup's one-time construction dominates the tested 500-shot total. The 9.96% figure is a warm per-shot saving against CM for that configuration; it is not a total-workload or live-hardware saving.
4. The study demonstrates a reproducible selector and a measured accuracy–runtime tradeoff, with clear limits on generalization. The VQC is simulated, and neither a quantum advantage nor deployment on a real-time controller was tested.

## Completion checks

- [ ] The abstract, results, and conclusion use the same three claims above and the same denominators.
- [ ] Each number in the report has a repo table or note listed in the [writing guide](../paper/REPORT_WRITING_GUIDE.md).
- [ ] Figure captions identify the sample, decoder implementation, timing mode, and whether a number is measured or calculated.
- [ ] The literature review centers the specified Chongder preprint and cites Google's original hardware paper separately as the data source.
- [ ] The report contains the main test tradeoff figure, the PM–router–CM runtime figure, the held-out results table, and the paired-difference table.
- [ ] The unrun cached-loading section, unavailable DEM, single timed configuration/CPU, stored-versus-recomputed prediction mismatch, and no total saving at 500 shots are stated plainly.
- [ ] The final report and cited small figures/tables are in Git; raw shots, full data, and trained model binaries remain outside Git.
