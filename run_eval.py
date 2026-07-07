"""Evaluation entry point: runs one (dataset, model, condition, seed) cell.

    python run_eval.py --dataset MATH-500 --model Llama-3.3-70B-Instruct \
        --condition Full_SMAT --seed 1

Datasets: full MATH-500 (500 tasks) and the GPQA main set (448 questions),
evaluated in canonical benchmark order under the prequential protocol; runs
differ only in decoding seed. Serving: vLLM 0.8.2, bfloat16, tensor
parallelism 4 (70B-class) / 1 (8B), max context 4,096.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from smat import run_condition, DEFAULT_AGENT_PROMPTS, VLLMBackend  # noqa: E402

MODEL_PORTS = {
    "Llama-3.3-70B-Instruct": ("meta-llama/Llama-3.3-70B-Instruct", 8000),
    "Qwen2.5-72B-Instruct": ("Qwen/Qwen2.5-72B-Instruct", 8001),
    "Llama-3-8B-Instruct": ("meta-llama/Meta-Llama-3-8B-Instruct", 8002),
}


def load_tasks(dataset: str) -> list[dict]:
    """Load MATH-500 (500 tasks) or GPQA main (448 questions) in canonical order."""
    from datasets import load_dataset  # lazy import
    if dataset.upper().startswith("MATH"):
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        return [{"id": i, "problem": r["problem"], "answer": r["answer"],
                 "subject": r.get("subject", ""), "level": r.get("level", "")}
                for i, r in enumerate(ds)]
    ds = load_dataset("Idavidrein/gpqa", "gpqa_main", split="train")
    tasks = []
    for i, r in enumerate(ds):
        options = [r["Correct Answer"], r["Incorrect Answer 1"],
                   r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        rng = random.Random(i)  # deterministic per-task option order
        order = list(range(4))
        rng.shuffle(order)
        letters = "ABCD"
        shuffled = [options[j] for j in order]
        correct_letter = letters[order.index(0)]
        prompt = r["Question"] + "\n\n" + "\n".join(
            f"{letters[k]}. {opt}" for k, opt in enumerate(shuffled))
        tasks.append({"id": i, "question": prompt, "answer": correct_letter,
                      "domain": r.get("High-level domain", "")})
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["MATH-500", "GPQA"])
    ap.add_argument("--model", required=True, choices=list(MODEL_PORTS))
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-tasks", type=int, default=None,
                    help="optional cap for smoke tests (full runs use all tasks)")
    ap.add_argument("--base-url", default=None, help="override the vLLM base URL")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model_id, port = MODEL_PORTS[args.model]
    base_url = args.base_url or f"http://localhost:{port}"
    backend = VLLMBackend(model=model_id, base_url=base_url, seed=args.seed)

    tasks = load_tasks(args.dataset)
    if args.n_tasks:
        tasks = tasks[: args.n_tasks]

    outcomes = asyncio.run(run_condition(
        args.condition, backend, DEFAULT_AGENT_PROMPTS, args.dataset, tasks))

    n = len(outcomes)
    acc = 100.0 * sum(o.correct for o in outcomes) / n
    tokens = sum(o.tokens for o in outcomes) / n
    recon = 100.0 * sum(o.reconciled for o in outcomes) / n
    result = {
        "dataset": args.dataset, "model": args.model,
        "condition": args.condition, "seed": args.seed,
        "n_tasks": n, "accuracy": round(acc, 2),
        "mean_tokens_per_task": round(tokens, 1),
        "reconciliation_rate": round(recon, 1),
        "outcomes": [o.__dict__ for o in outcomes],
    }
    out = args.out or (
        f"results/{args.dataset}_{args.model}_{args.condition}_seed{args.seed}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{args.dataset}/{args.model}/{args.condition}/seed{args.seed}: "
          f"acc={acc:.2f}% tokens/task={tokens:.0f} -> {out}")


if __name__ == "__main__":
    main()
