# Paper workspace

The Week 3 held-out accuracy comparison and separate same-shot runtime experiment are complete. Write the final report from the saved results; the follow-up cached-lookup reload in notebook 05 section 14 was not run because the original decoder error model is unavailable.

Start with the [report-writing guide](REPORT_WRITING_GUIDE.md). It specifies the argument and evidence for every section, centers the [Chongder 2026 inspiration study](https://arxiv.org/abs/2607.05814) in the literature review, and maps each main graph/table to its repository file. The [two-day completion plan](../docs/PROJECT_COMPLETION_PLAN.md) assigns four writing roles.

The core result is an accuracy–cost tradeoff: the frozen router improves on always-PyMatching at about 50% correlated-matching use, while always-correlated-matching remains more accurate. An exact lookup gives a lower **warm** per-shot runtime than correlated matching on one 500-shot recomputed-decoder configuration, but its construction cost prevents a total saving on that tested workload. Keep the 100,000-shot stored-prediction accuracy result separate from the 500-shot recomputed-decoder timing result.

The **lookup router** is the same frozen VQC routing rule implemented faster for one fixed experiment configuration: score every reachable syndrome-summary combination once, store its PM/CM choice, then use a table read to choose the decoder for each shot. It does not replace either decoder or use test labels to build the table. The [report guide's Section 4.2](REPORT_WRITING_GUIDE.md) gives the exact mechanism and limits.

Main evidence: [final result note](../results/model_scores/week3_final.md), [held-out accuracy figure](../results/figures/week3_test_ler_vs_cm_usage.png), and [measured PM–lookup-router–CM runtime figure](../results/figures/week3_lookup_measured_runtime_repetitions.png). The report should use only measured or explicitly calculated results from the repository.
