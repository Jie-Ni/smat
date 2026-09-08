# Local benchmark inputs

Benchmark question files are kept outside the current public working tree. Obtain the data through its official distribution and comply with its access conditions. Model weights are not bundled.

The historical MATH execution path expects a list of objects with `id`, `problem`, and `answer` (or a compatible `solution` field), plus available subject/type fields for taxonomy routing. The historical GPQA path expects `id`, `question`, `answer`, and `domain`; `question` includes the answer choices and `answer` is the correct letter.

`prepare_gpqa.py` is the preserved historical local preparation helper. It requires the optional `datasets` dependency and access to the indicated dataset. It is not a task-version lock for the revised study. Its output `gpqa_main.jsonl` is ignored by Git.

All local `data/*.jsonl` files are ignored by default. The previously tracked MATH task copy remains in historical commit `fcc5204952f782e27365077d8811f2823e743a53` but is removed from this minimal code working tree.
