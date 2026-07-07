"""Prepare the GPQA main set locally (448 questions).

GPQA is a gated dataset and is NOT redistributed in this repository. Accept
its terms at https://huggingface.co/datasets/Idavidrein/gpqa (and
``huggingface-cli login``), then run:

    python data/prepare_gpqa.py

This writes ``data/gpqa_main.jsonl`` with one task per line:
``{"id", "question", "answer", "domain"}`` where ``question`` contains the
stem plus four options (A-D, deterministically shuffled per task) and
``answer`` is the correct option letter. Keep the file local; do not commit
or publish it.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


def main() -> None:
    from datasets import load_dataset  # requires: pip install datasets

    ds = load_dataset("Idavidrein/gpqa", "gpqa_main", split="train")
    out = Path(__file__).resolve().parent / "gpqa_main.jsonl"
    letters = "ABCD"
    with out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(ds):
            options = [r["Correct Answer"], r["Incorrect Answer 1"],
                       r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
            order = list(range(4))
            random.Random(i).shuffle(order)  # deterministic per-task order
            shuffled = [options[j] for j in order]
            prompt = r["Question"] + "\n\n" + "\n".join(
                f"{letters[k]}. {opt}" for k, opt in enumerate(shuffled))
            f.write(json.dumps({
                "id": i,
                "question": prompt,
                "answer": letters[order.index(0)],
                "domain": r.get("High-level domain", ""),
            }, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({i + 1} tasks) - keep this file local (gated dataset)")


if __name__ == "__main__":
    main()
