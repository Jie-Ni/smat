# Results data

Machine-readable versions of the results reported in the paper
"Decision-level information fusion through persistent team-level self-models
in multi-agent large language model systems".

| File | Contents (paper reference) |
|---|---|
| `table1_accuracy_grid.csv` | Nine-condition accuracy grid, mean ± SD over 3 runs (Table 1) |
| `table2_aggregate_contrasts.csv` | Task-count-weighted contrasts, Cohen's h, BH-FDR p (Table 2); Single/Hedge rows are post-specification, descriptive (no adjusted p) |
| `table3_runlevel_sign_tests.csv` | Run-level robustness over 18 run cells (Table 3) |
| `table4_warmup_audit.csv` | Warm-up sensitivity, 5 seeds (Table 4) |
| `table5_sc_sweep.csv` | Self-consistency budget sweep k=3/5/10 (Table 5) |
| `classifier_noise_audit.csv` | Injected label-noise audit (Fig. 5) |
| `token_costs.csv` | Per-condition token decomposition and reconciliation rates (Supplementary Table S7) |
| `capability_matrix_converged.csv` | Converged capability matrix, MATH-500/Llama-3.3-70B (Supplementary Table S8) |
| `blind_spot_audit.csv` | Blind-spot flag audit on the same configuration |

Notes:

- Accuracies are percentages; deltas are percentage points (pp).
- This directory contains the **summary-level results reported in the paper**
  (cell means, SDs, contrasts, audits). Per-task outputs are regenerated with
  `run_eval.py`; GPQA question text is not redistributed, in accordance with
  the dataset's gated-access terms.
- The three runs per cell differ only in decoding seed (1/2/3); task order is
  the canonical benchmark order.
