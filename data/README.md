# Task data

Input data consumed by the SMAT modules. SMAT is training-free: the
self-model learns online from task outcomes, so "data" here means the task
streams the team works through.

| File | Contents |
|---|---|
| `math500.jsonl` | The complete MATH-500 evaluation set (500 problems; derived from Hendrycks et al.'s MIT-licensed MATH dataset). One task per line: `{id, problem, answer, subject, level}`. |
| `prepare_gpqa.py` | Builds `gpqa_main.jsonl` (448 questions) locally. GPQA is **gated** and is not redistributed here — accept its terms on Hugging Face first, then run the script. Keep the generated file local. |

Task records feed directly into `smat.conditions.run_condition` and
`smat.taxonomy.classify`; the `subject` / `domain` fields drive the
five-category routing taxonomy, and each verified outcome becomes one
observation for the self-model (see `skills/smat-vibecoding/` for using the
same loop with your own agents and your own task stream).
