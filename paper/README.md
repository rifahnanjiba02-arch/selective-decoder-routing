# Paper workspace

The final manuscript will use the results produced by [notebook 05](../notebooks/05_final_evaluation.ipynb). The held-out test and trained-router timing runs are pending; no final benefit or speedup claim is recorded yet.

## Outline

1. **Question and scope:** Select between stored PyMatching and correlated-matching predictions for new shots within the published experiments. Keep the rescue target separate from the final logical error rate (LER).
2. **Data and protocol:** Dataset revision, published splits, 50,000 train / 10,000 validation / one predeclared 100,000-row test sample, seed 42, permitted features, and the test-closed rule.
3. **Frozen choice:** Task 3's 50% CM-usage budget, validation sweep, VQC model and threshold, saved preprocessing, and reload check.
4. **Held-out stored-prediction result:** On identical ordered test rows, compare always-PyMatching, always-correlated-matching, the frozen router, and the oracle. Report LER, CM use, rescues, harms, paired LER differences, and descriptive basis/distance/rounds groups.
5. **Separate runtime experiment:** Use Task 1's aligned raw-shot method and PyMatching 2.4.0 recomputed predictions. Report the same-shot PM, CM, and full routed times, decoder construction time, recomputed LER, prediction mismatches, and a measured LER-versus-time figure.
6. **Limits:** Simulated VQC, within-experiment scope, single held-out comparison, one timing configuration and CPU, and the difference between stored and recomputed decoder predictions.

Commit the small final figures and tables after notebook 05 runs. Keep raw shots, generated feature tables, model files, and downloaded archives outside Git.
