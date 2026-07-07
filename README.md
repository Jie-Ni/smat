# SMAT — Self-Modeling Agent Teams

Multi-agent LLM pipelines usually assign tasks by round-robin or fixed rules:
no record tracks that one agent is reliable on number theory while another
keeps failing at geometry with high confidence. **SMAT** gives an agent team a
persistent, continuously refreshed **team-level self-model** — a per-agent
capability matrix, a blind-spot registry, and a calibration tracker, updated
every five completed tasks — and routes each new task to the agents and
verifiers most likely to get it right. The team gets better the more it works.

Companion code and data for the paper *"Decision-level information fusion
through persistent team-level self-models in multi-agent large language model
systems"*.

## Give your own agents a self-model (the skill)

The fastest way to use this work is `skills/smat-vibecoding/` — a drop-in
skill that transplants the mechanism onto **your existing agent team**:
subagents in an agentic coding tool (e.g. Claude Code), personas in a custom
multi-agent framework, or any setup where more than one worker takes tasks.

What your team gains:

- **It learns who is good at what.** Every finished task is logged (agent,
  task category, self-rated confidence, verified outcome); an exponentially
  weighted capability matrix keeps the estimates current.
- **New tasks go to the right agent automatically**, with an overconfidence
  penalty for agents whose confidence keeps disagreeing with their results.
- **Known weak spots trigger verification.** When an agent is flagged as
  blind on a category (confident but wrong), the dispatcher tells you to have
  a second agent check its work.
- **It self-corrects.** Estimates refresh every five tasks; borderline
  blind-spot flags clear on their own once the evidence improves.

### Quickstart

Copy `skills/smat-vibecoding/` into your tool's skills directory, or use the
zero-dependency CLI directly:

```bash
# once per project: name your agents and a small task taxonomy
python skills/smat-vibecoding/smat_team.py init \
    --agents planner,executor,reviewer \
    --categories coding,debugging,research,writing,review

# before delegating a task: who should take it?
python skills/smat-vibecoding/smat_team.py dispatch --category coding
# -> {"primary": "executor", "verifier": null, "full_ensemble": false}

# after the task, record the VERIFIED outcome (tests passed, user accepted)
python skills/smat-vibecoding/smat_team.py record \
    --agent executor --category coding --confidence 4 --outcome success

# inspect the team: capability matrix, "!" marks blind spots
python skills/smat-vibecoding/smat_team.py status
```

State lives in `.smat/state.json`. Two rules make or break it: only record
outcomes you can verify, and give the model a warm-up — routing is
near-random for roughly the first 25 tasks and sharpens quickly after that.
See `skills/smat-vibecoding/SKILL.md` for the full loop and guardrails.

## Main experiment code

`src/smat/` contains the modules behind the paper's experiments:

```
self_model.py    S = (C_hat, B, Q) and the derived dispatch policy (Algorithm 1)
conditions.py    the nine experimental conditions, prequential protocol
extraction.py    rule-based answer extraction + two-stage SymPy scoring
taxonomy.py      T=5 routing categories (MATH subject fold, GPQA rules)
arbitration.py   primary/verifier arbitration
hedge.py         feedback-matched weighted-majority control
llm_backend.py   vLLM / OpenAI / Anthropic clients
prompts.py       planner / executor / reviewer system prompts
```

The modules compose as a library — hand `smat.conditions.run_condition` a
backend, the role prompts, and a task list, and it executes any condition
under the prequential protocol:

```python
from smat import run_condition, DEFAULT_AGENT_PROMPTS, VLLMBackend
outcomes = await run_condition("Full_SMAT", VLLMBackend(), DEFAULT_AGENT_PROMPTS,
                               "MATH-500", tasks)
```

All constants live in `configs/default.yaml`; backbones are served with
vLLM (`scripts/launch_vllm.sh`).

## Data

`data/` holds the task data the system runs on: the complete MATH-500 set
(`math500.jsonl`, MIT-licensed) and a preparation script for the GPQA main
set (`prepare_gpqa.py` — GPQA is gated and not redistributed; build it
locally after accepting its terms). SMAT is training-free: the self-model
learns online from these task streams. See `data/README.md`.

## Install

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
python -m pytest tests/ -q   # 17 unit tests
```

## License

See `LICENSE`.
